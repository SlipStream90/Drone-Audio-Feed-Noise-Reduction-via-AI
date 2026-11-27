"""AI post-filter stage after the DSP front-end.

Default ("auto") = DPDFNet (your fine-tuned .pth / ONNX). ClearerVoice-Studio
(prefer="clearvoice"; env CLEARVOICE_MODEL, default MossFormerGAN_SE_16K) and
NVIDIA RE-USE via audio.cpp (prefer="reuse" / enhance_with_reuse()) are
backup backends, not run by default.

Backend priority (first that works wins):
  1. "finetuned_onnx" : dpdfnet_finetuned.onnx exported from YOUR finetuned
     .pth (see export_finetuned_to_onnx.py). Runs on onnxruntime (CPU) -
     light, fast, and safe to bundle into a PyInstaller exe.
  2. "torch"          : direct PyTorch inference of the finetuned .pth using
     the DPDFNet repo model code (auto-cloned with git on first use).
     This is the default working path for YOUR finetuned weights.
  3. "onnx_base"      : base dpdfnet2 model via the `dpdfnet` PyPI package
     (ONNX, auto-downloaded on first use). Last resort before bypass.
  4. "bypass"         : return DSP output unchanged (never fails).

Only numpy/scipy required for the bypass path; onnxruntime / torch / dpdfnet
are used opportunistically.
"""

import os
import subprocess
import sys

import numpy as np
from scipy import signal as scipy_signal

HERE = os.path.dirname(os.path.abspath(__file__))
# Frozen exe: weights/repo/runtime are shipped NEXT TO the .exe (the build
# script copies them); from source they sit next to this file.
_BASES = ([os.path.dirname(sys.executable)]
          if getattr(sys, "frozen", False) else []) + [HERE]


def _first_existing(*parts):
    for base in _BASES:
        p = os.path.join(base, *parts)
        if os.path.exists(p):
            return p
    return os.path.join(HERE, *parts)


DEFAULT_PTH = _first_existing("DFN2_finetune", "dpdfnet_finetuned (1).pth")
DEFAULT_ONNX = _first_existing("dpdfnet_finetuned.onnx")
REPO_DIR = _first_existing("dpdfnet_repo")
REPO_URL = "https://github.com/ceva-ip/DPDFNet"
SR = 16000


def find_finetuned_pth(explicit=None):
    cands = []
    if explicit:
        cands.append(explicit)
    cands += [DEFAULT_PTH,
              os.path.join(HERE, "DFN2_finetune", "dpdfnet_finetuned.pth"),
              os.path.join(HERE, "dpdfnet_finetuned.pth")]
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return None


def _resample(audio, src, dst):
    if src == dst:
        return np.asarray(audio, dtype=np.float32)
    n = int(len(audio) * dst / src)
    return scipy_signal.resample(np.asarray(audio, dtype=np.float32),
                                 n).astype(np.float32)


def _chunked_process(audio, fs, chunk_s, fn):
    """Run fn(chunk_16k)->enhanced_16k over chunks with crossfade."""
    audio16 = _resample(audio, fs, SR)
    if audio16.size == 0:
        raise ValueError("AI post-filter: empty input signal")
    chunk = max(int(chunk_s * SR), SR)
    overlap = min(int(0.5 * SR), chunk // 2)
    if len(audio16) <= chunk:
        out = fn(audio16)
    else:
        out = np.zeros_like(audio16)
        weight = np.zeros_like(audio16)
        fade = np.linspace(0, 1, overlap, dtype=np.float32)
        pos = 0
        while pos < len(audio16):
            end = min(pos + chunk, len(audio16))
            enh = np.asarray(fn(audio16[pos:end]), dtype=np.float32).reshape(-1)
            if len(enh) != end - pos:  # backend length drift: align safely
                m = min(len(enh), end - pos)
                tmp = np.zeros(end - pos, dtype=np.float32)
                tmp[:m] = enh[:m]
                enh = tmp
            n = end - pos
            w = np.ones(n, dtype=np.float32)
            if pos > 0:
                m = min(overlap, n)
                w[:m] = fade[:m]
            if end < len(audio16):
                m = min(overlap, n)
                w[-m:] = np.minimum(w[-m:], fade[::-1][:m])
            out[pos:end] += enh[:n] * w
            weight[pos:end] += w
            pos += chunk - overlap if end < len(audio16) else n
        out = out / np.maximum(weight, 1e-8)
    return _resample(out, SR, fs)

# ---------------------------------------------------------------------------
# backend 1: finetuned ONNX (exported from the .pth)


def _run_finetuned_onnx(audio, fs, onnx_path):
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path,
                                providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    def fn(chunk):
        x = np.expand_dims(chunk.astype(np.float32), 0)
        out = sess.run(None, {in_name: x})[0]
        return np.asarray(out).reshape(-1).astype(np.float32)

    enh = _chunked_process(audio, fs, 8.0, fn)
    return enh, f"AI: finetuned ONNX ({os.path.basename(onnx_path)})"

# ---------------------------------------------------------------------------
# backend 2: base dpdfnet2 via PyPI ONNX package


def _run_onnx_base(audio, fs):
    import dpdfnet
    enh = dpdfnet.enhance(np.asarray(audio, dtype=np.float32),
                          int(fs), model="dpdfnet2")
    enh = np.asarray(enh, dtype=np.float64)
    n = min(len(enh), len(audio))
    if n == 0:
        raise RuntimeError("base dpdfnet2 returned empty audio")
    return enh[:n], "AI: base dpdfnet2 (ONNX, pretrained)"

# ---------------------------------------------------------------------------
# backend 3: torch + finetuned .pth + DPDFNet repo code


def _ensure_repo():
    model_dir = os.path.join(REPO_DIR, "model")
    if os.path.isfile(os.path.join(model_dir, "dpdfnet.py")):
        return model_dir
    res = subprocess.run(
        ["git", "clone", "--quiet", "--depth=1", REPO_URL, REPO_DIR],
        capture_output=True, text=True, timeout=300)
    if res.returncode != 0 or not os.path.isfile(
            os.path.join(model_dir, "dpdfnet.py")):
        raise RuntimeError("Could not clone DPDFNet repo: "
                           + (res.stderr or "unknown git error")[-500:])
    return model_dir


def _run_torch_pth(audio, fs, pth_path):
    import torch
    model_dir = _ensure_repo()
    # Isolate the repo import: the repo's model/dpdfnet.py must shadow the
    # pip-installed `dpdfnet` ONNX package during THIS import only, then
    # everything is restored so later `import dpdfnet` still finds pip's.
    saved_path = list(sys.path)
    saved_mods = {m: sys.modules.get(m)
                  for m in ("dpdfnet", "multiframe", "modules", "utils")}
    try:
        if model_dir not in sys.path:
            sys.path.insert(0, model_dir)
        for mod in ("dpdfnet", "multiframe", "modules", "utils"):
            sys.modules.pop(mod, None)
        from dpdfnet import DPDFNet  # noqa: E402  (repo model code)
        device = torch.device("cuda" if torch.cuda.is_available()
                              else "cpu")
        model = DPDFNet(dprnn_num_blocks=2, samplerate=SR)
        sd = torch.load(pth_path, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "model" in sd:
            sd = sd["model"]
        model.load_state_dict(sd, strict=True)
        model.to(device).eval()

        def fn(chunk):
            t = torch.tensor(chunk, dtype=torch.float32).unsqueeze(0)
            t = t.to(device)
            with torch.no_grad():
                enh, _ = model(t)
            return enh.squeeze(0).cpu().numpy().astype(np.float32)

        enh = _chunked_process(audio, fs, 8.0, fn)
        info = (f"AI: finetuned .pth via torch "
                f"({os.path.basename(pth_path)}, {device})")
    finally:
        sys.path[:] = saved_path
        for mod, ref in saved_mods.items():
            if ref is None:
                sys.modules.pop(mod, None)
            else:
                sys.modules[mod] = ref
    return enh, info

# ---------------------------------------------------------------------------
# backend 0: NVIDIA RE-USE (GGUF) via the audio.cpp runtime (CUDA or CPU)

# Frozen exe: tools/ and models/ sit next to the .exe (copied by the build
# script); from source they sit next to this file.
REUSE_MODEL = next((os.path.join(b, "models", "reuse-nemotronlabs-f32.gguf")
                    for b in _BASES if os.path.isfile(os.path.join(
                        b, "models", "reuse-nemotronlabs-f32.gguf"))),
                   os.path.join(HERE, "models",
                                "reuse-nemotronlabs-f32.gguf"))
REUSE_CLI_CANDIDATES = [os.path.join(b, "tools", d, "audiocpp_cli.exe")
                        for b in _BASES for d in ("audio_cuda", "audio.cpp")]
REUSE_CHUNK_S = 10.0   # keeps the STFT/Mamba graph small in 6 GB VRAM


def _reuse_cli():
    for c in REUSE_CLI_CANDIDATES:
        if os.path.isfile(c):
            return c
    return None


def _reuse_has_cuda(cli):
    try:
        r = subprocess.run([cli, "--version"], capture_output=True,
                           text=True, timeout=30, cwd=os.path.dirname(cli))
        for line in (r.stdout + r.stderr).splitlines():
            if line.lower().startswith("backends:"):
                return "cuda" in line.lower()
    except Exception:  # noqa: BLE001
        pass
    return False


def _reuse_once(cli, model, backend, in_wav, out_wav, chunk_s):
    cmd = [cli, "--task", "s2s", "--family", "reuse", "--model", model,
           "--backend", backend, "--audio", in_wav, "--out", out_wav]
    if chunk_s and chunk_s > 0:
        cmd += ["--request-option", f"audio_chunk_duration_sec={chunk_s}",
                "--request-option", "audio_chunk_overlap_sec=1"]
    r = subprocess.run(cmd, capture_output=True, text=True,
                       cwd=os.path.dirname(cli), timeout=1800)
    if r.returncode != 0 or not os.path.isfile(out_wav):
        tail = (r.stderr or r.stdout or "")[-250:].strip()
        raise RuntimeError(f"rc={r.returncode} {tail}")


def _run_reuse(audio, fs, model_path=None, backend="auto"):
    import tempfile
    from scipy.io import wavfile
    cli = _reuse_cli()
    model = model_path or REUSE_MODEL
    if cli is None:
        raise RuntimeError("audiocpp_cli.exe not found (tools/audio_cuda or "
                           "tools/audio.cpp)")
    if not os.path.isfile(model):
        raise RuntimeError(f"RE-USE model missing: {model}")
    a16 = _resample(audio, fs, SR)
    if a16.size == 0:
        raise ValueError("RE-USE: empty input signal")
    order = (["cuda", "cpu"] if backend == "auto" and _reuse_has_cuda(cli)
             else ["cpu"] if backend == "auto" else [backend])
    with tempfile.TemporaryDirectory() as td:
        in_wav = os.path.join(td, "in.wav")
        out_wav = os.path.join(td, "out.wav")
        wavfile.write(in_wav, SR, a16.astype(np.float32))
        used, errs = None, []
        for be in order:
            try:
                _reuse_once(cli, model, be, in_wav, out_wav, REUSE_CHUNK_S)
                used = be
                break
            except Exception as ex:  # noqa: BLE001  (cuda OOM -> try cpu)
                errs.append(f"{be}: {ex}"[:200])
        if used is None:
            raise RuntimeError("; ".join(errs))
        sr_o, y = wavfile.read(out_wav)
    y = np.asarray(y)
    if y.dtype.kind in "iu":
        y = y.astype(np.float32) / float(np.iinfo(y.dtype).max + 1)
    y = y.astype(np.float32)
    if y.ndim == 2:
        y = y.mean(axis=1)
    y = _resample(y, int(sr_o), fs)
    n = len(audio)
    out = np.zeros(n, dtype=np.float32)
    m = min(n, len(y))
    out[:m] = y[:m]
    return out, (f"AI: NVIDIA RE-USE ({os.path.basename(model)}) via "
                 f"audio.cpp [{used}]")

_CV_CACHE = {}
CLEARVOICE_MODEL = os.environ.get("CLEARVOICE_MODEL", "MossFormerGAN_SE_16K")


def _run_clearvoice(audio, fs, model=None):
    """ClearerVoice-Studio speech enhancement (pip install clearvoice).
    16 kHz models run at the pipeline rate; MossFormer2_SE_48K is run at
    48 kHz and resampled back. Model is loaded once and cached."""
    import tempfile
    from scipy.io import wavfile
    from clearvoice import ClearVoice
    model = model or CLEARVOICE_MODEL
    rate = 48000 if "48K" in model else 16000
    if model not in _CV_CACHE:
        # ClearVoice resolves "checkpoints/<model>" against the working
        # directory, so build it from the folder that holds the weights
        # (next to the exe, or the project folder).
        base = next((b for b in _BASES if os.path.isfile(os.path.join(
            b, "checkpoints", model, "last_best_checkpoint"))), _BASES[0])
        cwd = os.getcwd()
        try:
            os.makedirs(base, exist_ok=True)
            os.chdir(base)
            _CV_CACHE[model] = ClearVoice(task="speech_enhancement",
                                          model_names=[model])
        finally:
            os.chdir(cwd)
    cv = _CV_CACHE[model]
    a_in = _resample(audio, fs, rate)
    with tempfile.TemporaryDirectory() as td:
        p = os.path.join(td, "in.wav")
        wavfile.write(p, rate, a_in.astype(np.float32))
        y = cv(input_path=p, online_write=False)
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    y = _resample(y, rate, fs)
    out = np.zeros(len(audio), dtype=np.float32)
    m = min(len(out), len(y))
    out[:m] = y[:m]
    return out, f"AI: ClearerVoice {model} ({rate // 1000} kHz)"


def enhance_with_reuse(audio, fs, model_path=None, backend="auto"):
    """Run NVIDIA RE-USE (audio.cpp). Returns (audio, info). Never raises:
    on failure returns the input unchanged with an explanatory info string
    containing 'bypassed'."""
    audio = np.nan_to_num(np.asarray(audio, dtype=np.float64),
                          nan=0.0, posinf=0.0, neginf=0.0)
    if audio.size == 0:
        return audio, "RE-USE bypassed (empty input)"
    try:
        return _run_reuse(audio, fs, model_path, backend)
    except Exception as ex:  # noqa: BLE001
        return audio, f"RE-USE bypassed: {type(ex).__name__}: {ex}"[:400]

# ---------------------------------------------------------------------------
# public entry

REUSE_AFTER_DSP = "reuse_after_dsp"


def enhance_stages(stages, fs, prefer="auto"):
    """Run the AI step for a pipeline result. Every backend works on the
    noisy main channel (stages["noisy"]) except "reuse_after_dsp", which runs
    NVIDIA RE-USE on the DSP output (stages["dsp_out"]).

    Returns (audio, info); info states which input was used. Never raises.
    """
    if prefer == REUSE_AFTER_DSP:
        y, info = enhance_with_reuse(stages["dsp_out"], fs)
        if "bypassed" not in info:
            info += " - input: DSP output"
        return y, info
    return enhance_with_ai(stages["noisy"], fs, prefer=prefer)


def enhance_with_ai(audio, fs, pth_path=None, onnx_path=None,
                    prefer="auto"):
    """Enhance DSP output with the AI post-filter.

    Returns (enhanced_audio_float64, info_string). Never raises: on total
    failure returns the input unchanged with an explanatory info string.
    """
    audio = np.nan_to_num(np.asarray(audio, dtype=np.float64),
                          nan=0.0, posinf=0.0, neginf=0.0)
    if audio.size == 0 or not np.isfinite(float(fs)) or fs <= 0:
        return np.asarray(audio, dtype=np.float64), "AI bypassed (empty input)"
    order = ([prefer] if prefer != "auto"
             else ["finetuned_onnx", "torch", "onnx_base"])
    errors = []
    for backend in order:
        try:
            if backend == "reuse":
                return _run_reuse(audio, fs)
            if backend == "finetuned_onnx":
                op = onnx_path or DEFAULT_ONNX
                if not os.path.isfile(op):
                    # maybe exported next to the pth?
                    alt = os.path.join(HERE, "DFN2_finetune",
                                       "dpdfnet_finetuned.onnx")
                    op = alt if os.path.isfile(alt) else op
                if not os.path.isfile(op):
                    errors.append("finetuned ONNX not found "
                                  "(run export_finetuned_to_onnx.py)")
                    continue
                return _run_finetuned_onnx(audio, fs, op)
            if backend == "clearvoice":
                return _run_clearvoice(audio, fs)
            if backend == "onnx_base":
                return _run_onnx_base(audio, fs)
            if backend == "torch":
                pp = find_finetuned_pth(pth_path)
                if pp is None:
                    errors.append("finetuned .pth not found in "
                                  "DFN2_finetune/")
                    continue
                return _run_torch_pth(audio, fs, pp)
        except Exception as ex:  # keep trying next backend
            errors.append(f"{backend}: {type(ex).__name__}: {ex}"[:220])
    info = ("AI bypassed (DSP-only). " + " | ".join(errors))[:600]
    return audio, info
