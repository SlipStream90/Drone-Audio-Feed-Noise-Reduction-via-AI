"""AI post-filter stage: DPDFNet enhancement after the DSP front-end.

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
DEFAULT_PTH = os.path.join(HERE, "DFN2_finetune",
                           "dpdfnet_finetuned (1).pth")
DEFAULT_ONNX = os.path.join(HERE, "dpdfnet_finetuned.onnx")
REPO_DIR = os.path.join(HERE, "dpdfnet_repo")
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
    chunk = int(chunk_s * SR)
    overlap = int(0.5 * SR)
    if len(audio16) <= chunk:
        out = fn(audio16)
    else:
        out = np.zeros_like(audio16)
        weight = np.zeros_like(audio16)
        fade = np.linspace(0, 1, overlap, dtype=np.float32)
        pos = 0
        while pos < len(audio16):
            end = min(pos + chunk, len(audio16))
            enh = fn(audio16[pos:end])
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
    if sys.path and not os.path.isdir(REPO_DIR):
        pass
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
# public entry


def enhance_with_ai(audio, fs, pth_path=None, onnx_path=None,
                    prefer="auto"):
    """Enhance DSP output with the AI post-filter.

    Returns (enhanced_audio_float64, info_string). Never raises: on total
    failure returns the input unchanged with an explanatory info string.
    """
    audio = np.asarray(audio, dtype=np.float64)
    order = ([prefer] if prefer != "auto"
             else ["finetuned_onnx", "torch", "onnx_base"])
    errors = []
    for backend in order:
        try:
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
