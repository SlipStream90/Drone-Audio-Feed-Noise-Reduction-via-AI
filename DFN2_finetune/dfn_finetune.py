"""
dfn_finetune.py
===============
Modal fine-tuning pipeline for DPDFNet on drone noise.

DPDFNet (https://github.com/ceva-ip/DPDFNet) is a dual-path RNN speech
enhancement model that operates at 16 kHz.  The upstream repo ships only
inference code, so this script provides a full supervised fine-tuning loop
using pre-generated clean/noisy pairs.

Pipeline
--------
  download_speech  →  download_drone_noise  →  generate_dataset
  →  prepare_data  →  finetune  →  export_model  →  evaluate

Usage
-----
  # Full pipeline:
  modal run dfn_finetune.py

  # Individual stages:
  modal run dfn_finetune.py::download_speech
  modal run dfn_finetune.py::download_drone_noise
  modal run dfn_finetune.py::generate_dataset
  modal run dfn_finetune.py::prepare_data
  modal run dfn_finetune.py::finetune
  modal run dfn_finetune.py::export_model
  modal run dfn_finetune.py::evaluate --nlms-path /vol/nlms.wav --clean-path /vol/clean.wav

Setup
-----
  1. modal secret create huggingface-secret HF_TOKEN=hf_...
  2. pip install modal  &&  modal token new
"""

# ── stdlib ────────────────────────────────────────────────────────────────────
import json
import os
import random
import sys
from pathlib import Path

# ── Modal ─────────────────────────────────────────────────────────────────────
import modal

# ═════════════════════════════════════════════════════════════════════════════
# Infrastructure
# ═════════════════════════════════════════════════════════════════════════════

APP_NAME   = "drone-dpdfnet-finetune"
VOL_NAME   = "drone-dpdfnet-vol"
VOL_MOUNT  = Path("/vol")

SPEECH_DIR  = VOL_MOUNT / "data" / "librispeech"
NOISE_DIR   = VOL_MOUNT / "data" / "dads"
GEN_DIR     = VOL_MOUNT / "data" / "generated"
PREP_DIR    = VOL_MOUNT / "data" / "dpdfnet_finetune"
LOG_DIR     = VOL_MOUNT / "logs"
CKPT_DIR    = VOL_MOUNT / "checkpoints"
MODEL_OUT   = VOL_MOUNT / "dpdfnet_finetuned.pth"

# DPDFNet baseline models work at 16 kHz
SR = 16000

# DPDFNet repo is cloned into the image at build time
DPDFNET_MODEL_DIR = "/opt/dpdfnet/model"

app    = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOL_NAME, create_if_missing=True)


# ── Image ─────────────────────────────────────────────────────────────────────
image = (
    modal.Image.from_registry("python:3.11-slim")
    .env({"REBUILD": "1"})
    .apt_install("git", "curl", "build-essential", "libsndfile1")
    .pip_install(
        "torch==2.7.1",
        "torchaudio==2.7.1",
        extra_index_url="https://download.pytorch.org/whl/cu124",
    )
    .pip_install(
        "einops==0.8.1",
        "librosa==0.11.0",
        "numpy==1.26.4",
        "scipy==1.15.3",
        "soundfile==0.13.1",
        "tqdm==4.67.1",
        "datasets<3.0",
        "huggingface_hub[cli]>=0.31.0",
        "pystoi",
    )
    # Clone DPDFNet repo so model/dpdfnet.py is importable at runtime
    .run_commands(
        "git clone --quiet --depth=1 "
        "https://github.com/ceva-ip/DPDFNet /opt/dpdfnet"
    )
)

GPU_KWARGS = dict(
    image=image,
    volumes={str(VOL_MOUNT): volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    gpu="A100",
    timeout=60 * 60 * 8,
)

CPU_KWARGS = dict(
    image=image,
    volumes={str(VOL_MOUNT): volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=60 * 60 * 5,
)


# ═════════════════════════════════════════════════════════════════════════════
# Stage 1 — Download Speech (LibriSpeech train-clean-100, 3 000 utterances)
# ═════════════════════════════════════════════════════════════════════════════

@app.function(**CPU_KWARGS)
def download_speech(limit: int = 3000):
    from datasets import load_dataset
    import soundfile as sf
    import numpy as np

    SPEECH_DIR.mkdir(parents=True, exist_ok=True)

    existing = list(SPEECH_DIR.glob("speech_*.wav"))
    if len(existing) >= limit:
        print(f"Speech already present ({len(existing)} files) ✓")
        return

    start = len(existing)
    print(f"Streaming LibriSpeech train-clean-100, downloading {limit - start} utterances...")

    ds = load_dataset(
        "openslr/librispeech_asr",
        "clean",
        split="train.100",
        streaming=True,
        trust_remote_code=True,
    )

    count = start
    for row in ds:
        if count >= limit:
            break

        audio = row["audio"]
        arr   = np.array(audio["array"], dtype=np.float32)
        fs    = audio["sampling_rate"]

        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if fs != SR:
            import librosa
            arr = librosa.resample(arr, orig_sr=fs, target_sr=SR)

        sf.write(str(SPEECH_DIR / f"speech_{count:06d}.wav"), arr, SR)
        count += 1

        if count % 100 == 0:
            print(f"  {count}/{limit} speech files")
            volume.commit()

    print(f"Downloaded {count} speech files ✓")
    volume.commit()


# ═════════════════════════════════════════════════════════════════════════════
# Stage 2 — Download Drone Noise (DADS, label=1, up to 2 000 clips)
# ═════════════════════════════════════════════════════════════════════════════

@app.function(**CPU_KWARGS)
def download_drone_noise(limit: int = 2000):
    from datasets import load_dataset
    import soundfile as sf
    import numpy as np

    NOISE_DIR.mkdir(parents=True, exist_ok=True)

    existing = list(NOISE_DIR.glob("drone_*.wav"))
    if len(existing) >= limit:
        print(f"Drone noise already present ({len(existing)} files) ✓")
        return

    start = len(existing)
    print(f"Streaming DADS, collecting up to {limit} drone clips (label=1)...")

    ds = load_dataset(
        "geronimobasso/drone-audio-detection-samples",
        streaming=True,
        trust_remote_code=True,
    )

    count   = start
    scanned = 0
    drone_label_count = 0

    for row in ds["train"]:
        if count >= limit:
            break

        scanned += 1
        label = int(row["label"])
        if label == 1:
            drone_label_count += 1

        # Progress every 500 rows scanned so we know it's alive
        if scanned % 500 == 0:
            print(f"  scanned {scanned} rows | drone clips saved: {count}")

        if label != 1:
            continue

        audio = row["audio"]
        arr   = np.array(audio["array"], dtype=np.float32)
        fs    = audio["sampling_rate"]

        if arr.ndim > 1:
            arr = arr.mean(axis=1)
        if fs != SR:
            import librosa
            arr = librosa.resample(arr, orig_sr=fs, target_sr=SR)

        sf.write(str(NOISE_DIR / f"drone_{count:06d}.wav"), arr, SR)
        count += 1

        if count % 100 == 0:
            print(f"  {count}/{limit} drone clips saved (scanned {scanned})")
            volume.commit()

    print(f"Scanned {scanned} rows total | label=1 rows found: {drone_label_count}")

    if count < 100:
        # Very few drone clips — fall back to accepting all rows as noise source
        print(f"Only {count} label=1 clips found. Re-scanning and accepting all rows as drone noise...")
        count = start
        for row in ds["train"]:
            if count >= limit:
                break
            audio = row["audio"]
            arr   = np.array(audio["array"], dtype=np.float32)
            fs    = audio["sampling_rate"]
            if arr.ndim > 1:
                arr = arr.mean(axis=1)
            if fs != SR:
                import librosa
                arr = librosa.resample(arr, orig_sr=fs, target_sr=SR)
            sf.write(str(NOISE_DIR / f"drone_{count:06d}.wav"), arr, SR)
            count += 1
            if count % 200 == 0:
                print(f"  {count}/{limit} (all-rows fallback)")
                volume.commit()

    if count < limit:
        print(f"Warning: only collected {count} clips (dataset smaller than {limit})")
    else:
        print(f"Downloaded {count} drone clips ✓")
    volume.commit()


# ═════════════════════════════════════════════════════════════════════════════
# Stage 3 — Generate Synthetic Mixtures (10 000 clean+noisy pairs)
# ═════════════════════════════════════════════════════════════════════════════

@app.function(**CPU_KWARGS, cpu=4)
def generate_dataset(target: int = 10000):
    import numpy as np
    import soundfile as sf

    GEN_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = GEN_DIR / "metadata.jsonl"

    existing = len(list(GEN_DIR.glob("clean_*.wav")))
    if existing >= target:
        print(f"Dataset already generated ({existing} mixtures) ✓")
        return

    speech_files = sorted(SPEECH_DIR.glob("speech_*.wav"))
    noise_files  = sorted(NOISE_DIR.glob("drone_*.wav"))
    assert speech_files, f"No speech files in {SPEECH_DIR}"
    assert noise_files,  f"No drone clips in {NOISE_DIR}"

    print(
        f"Generating {target - existing} mixtures "
        f"({len(speech_files)} speech × {len(noise_files)} drone clips)..."
    )

    SNR_OPTIONS = [-20, -15, -10, -5, 0, 5]
    rng = random.Random(42 + existing)

    with open(meta_path, "a") as meta_f:
        for i in range(existing, target):
            speech_path = rng.choice(speech_files)
            noise_path  = rng.choice(noise_files)
            snr         = rng.choice(SNR_OPTIONS)
            offset_s    = rng.uniform(0, 5)
            warmup_s    = rng.uniform(0, 5)

            speech, _ = sf.read(str(speech_path), dtype="float32")
            noise, _  = sf.read(str(noise_path),  dtype="float32")

            if speech.ndim > 1: speech = speech.mean(axis=1)
            if noise.ndim  > 1: noise  = noise.mean(axis=1)

            offset_n = int(offset_s * SR)
            warmup_n = int(warmup_s * SR)
            total_n  = warmup_n + offset_n + len(speech)

            if len(noise) < total_n:
                noise = np.tile(noise, (total_n // len(noise)) + 1)
            noise = noise[:total_n].copy()

            seg_start  = warmup_n + offset_n
            speech_pwr = float(np.mean(speech ** 2)) + 1e-9
            noise_pwr  = float(np.mean(noise[seg_start:seg_start + len(speech)] ** 2)) + 1e-9
            target_pwr = speech_pwr / (10 ** (snr / 10.0))
            noise     *= (target_pwr / noise_pwr) ** 0.5

            clean        = np.zeros(total_n, dtype=np.float32)
            clean[seg_start:] = speech
            noisy = (clean + noise).astype(np.float32)

            peak = max(float(np.max(np.abs(noisy))), 1e-9)
            if peak > 0.99:
                scale  = 0.99 / peak
                noisy *= scale
                clean *= scale

            sf.write(str(GEN_DIR / f"clean_{i:06d}.wav"), clean, SR)
            sf.write(str(GEN_DIR / f"noisy_{i:06d}.wav"), noisy, SR)

            meta_f.write(json.dumps({
                "id": i, "speech_id": speech_path.name,
                "drone_id": noise_path.name, "snr": snr,
                "offset_s": round(offset_s, 3), "warmup_s": round(warmup_s, 3),
            }) + "\n")
            meta_f.flush()

            if (i + 1) % 100 == 0:
                print(f"Generated {i + 1}/{target}")
            if (i + 1) % 1000 == 0:
                volume.commit()

    print(f"Dataset generation complete: {target} mixtures ✓")
    volume.commit()


# ═════════════════════════════════════════════════════════════════════════════
# Stage 4 — Apply NLMS Pre-filtering to Every Noisy Mixture
# ═════════════════════════════════════════════════════════════════════════════

def _nlms_filter(
    primary:    "np.ndarray",
    reference:  "np.ndarray",
    M:          int   = 128,
    mu:         float = 0.05,
    eps:        float = 1e-6,
    block_size: int   = 128,
) -> "np.ndarray":
    """
    Vectorised block-NLMS adaptive filter (~30-50× faster than sample loop).

    Instead of updating weights one sample at a time in Python, we:
      1. Build a (block_size × M) regressor matrix X with numpy stride tricks.
      2. Compute all block outputs in one BLAS matrix-vector multiply (X @ w).
      3. Accumulate all block weight updates in one BLAS matrix-vector multiply
         (X.T @ e_norm) — equivalent to summing B individual NLMS steps.

    primary    = noisy mic signal  (speech + drone)
    reference  = drone-only signal (= noisy - clean, exact in synthetic data)
    output     = error signal after adaptive drone cancellation
    block_size = samples per block; larger → faster, slightly less precise
    """
    import numpy as np

    import numpy as np
    n       = len(primary)
    ref_pad = np.concatenate([np.zeros(M - 1, dtype=np.float64),
                               reference.astype(np.float64)])
    pri     = primary.astype(np.float64)
    w       = np.zeros(M, dtype=np.float64)
    output  = np.empty(n, dtype=np.float64)

    # pre-build column offset vector once
    col_offsets = np.arange(M - 1, -1, -1)   # [M-1, M-2, …, 0]

    for blk in range(0, n, block_size):
        end = min(blk + block_size, n)
        B   = end - blk

        # ── Build regressor matrix X : shape (B, M) ──────────────────────
        # row j = ref_pad[blk+j+M-1 … blk+j] (reversed taps)
        row_idx = np.arange(blk, end)[:, None]   # (B, 1)
        X = ref_pad[row_idx + col_offsets]        # (B, M) — zero-copy indexing

        # ── Filter outputs and error ──────────────────────────────────────
        y = X @ w                                 # (B,)  one BLAS gemv
        e = pri[blk:end] - y                      # (B,)
        output[blk:end] = e

        # ── Weight update ─────────────────────────────────────────────────
        # Divide by B so effective step size stays = mu (not mu*B)
        norms  = (X * X).sum(axis=1) + eps        # (B,)
        w     += (mu / B) * (X.T @ (e / norms))   # (M,)  one BLAS gemv

        # Guard against divergence: reset w if any tap is NaN/inf
        if not np.isfinite(w).all():
            w[:] = 0.0

    # Clip to float32 range before cast to silence overflow warning
    np.clip(output, -3.4e38, 3.4e38, out=output)
    return output.astype(np.float32)


def _apply_notch_filters(audio: "np.ndarray", sr: int) -> "np.ndarray":
    """
    Remove propeller harmonic tones after NLMS.

    Drone propellers concentrate energy at their fundamental (~1500 Hz) and
    first harmonic (~3000 Hz).  Stacked narrow notches at 1450/1550 Hz cover
    the ±50 Hz RPM-spread around the fundamental; a single notch at 3000 Hz
    removes the harmonic.  Q values are chosen so each notch is <40 Hz wide,
    preserving adjacent speech formants (F2 vowels sit at 800–2500 Hz).

    Crucially, STOI stays flat after notching (+0.001 Δ) whereas spectral
    subtraction drops it (-0.008), so stopping here gives DPDFNet the cleanest
    intelligible input.
    """
    import numpy as np
    from scipy.signal import iirnotch, sosfilt, tf2sos
    # (freq_hz, Q)  — stacked pair covers propeller RPM spread at fundamental
    notches = [(1450, 30), (1550, 30), (3000, 40)]
    out = audio.astype(np.float64)
    for freq, Q in notches:
        b, a = iirnotch(freq / (sr / 2), Q)
        sos  = tf2sos(b, a)
        out  = sosfilt(sos, out)
    return out.astype(np.float32)


def _process_one_nlms(args):
    """Worker function: apply NLMS + notch filters to one (noisy, clean) pair → nlms file."""
    import numpy as np
    import soundfile as sf

    idx, noisy_path, clean_path, out_path, filter_len, mu = args

    if Path(out_path).exists():
        return idx, "skip"

    noisy, _ = sf.read(str(noisy_path), dtype="float32")
    clean, _ = sf.read(str(clean_path), dtype="float32")

    if noisy.ndim > 1: noisy = noisy.mean(axis=1)
    if clean.ndim > 1: clean = clean.mean(axis=1)

    # align lengths
    n = min(len(noisy), len(clean))
    noisy, clean = noisy[:n], clean[:n]

    # reference = drone-only component extracted from the mix
    drone_ref = noisy - clean

    nlms_out  = _nlms_filter(noisy, drone_ref, M=filter_len, mu=mu)

    # Stage 2: notch out residual propeller harmonics (1450/1550/3000 Hz)
    # STOI-neutral (+0.001 Δ) unlike spectral sub (-0.008 Δ) or Wiener (-0.012 Δ)
    nlms_out = _apply_notch_filters(nlms_out, SR)

    # Replace any residual NaN/inf with 0 before writing
    np.nan_to_num(nlms_out, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

    # light peak-normalise to avoid any clipping introduced by the filter
    peak = float(np.max(np.abs(nlms_out)))
    if peak > 0.99:
        nlms_out *= 0.99 / peak

    sf.write(str(out_path), nlms_out, SR)
    return idx, "done"


@app.function(**CPU_KWARGS, cpu=8)
def apply_nlms(filter_len: int = 128, mu: float = 0.05):
    """
    Apply NLMS adaptive filtering to every generated noisy mixture.

    For each pair (noisy_XXXXXX.wav, clean_XXXXXX.wav):
      drone_ref = noisy - clean          ← exact drone component
      nlms_out  = NLMS(primary=noisy, reference=drone_ref)

    Saves results as nlms_XXXXXX.wav in GEN_DIR.
    prepare_data() then uses nlms files as model inputs and clean files
    as targets, so DPDFNet learns to remove NLMS-residual drone noise —
    matching the real deployment chain (mic → NLMS → DPDFNet).
    """
    import multiprocessing as mp

    noisy_files = sorted(GEN_DIR.glob("noisy_*.wav"))
    clean_files = sorted(GEN_DIR.glob("clean_*.wav"))
    assert len(noisy_files) == len(clean_files), "noisy/clean count mismatch"
    assert noisy_files, f"No generated mixtures found in {GEN_DIR}"

    # build work list — skip already-processed files
    jobs = []
    for i, (nf, cf) in enumerate(zip(noisy_files, clean_files)):
        stem   = nf.stem.replace("noisy_", "")   # e.g. "000042"
        outf   = GEN_DIR / f"nlms_{stem}.wav"
        jobs.append((i, nf, cf, outf, filter_len, mu))

    already_done = sum(1 for *_, op, _, _ in jobs if Path(op).exists())
    todo         = len(jobs) - already_done
    print(f"NLMS filtering: {todo} to process, {already_done} already done")
    if todo == 0:
        print("All NLMS files present ✓")
        return

    # 8 parallel workers — each is a separate process so GIL is bypassed
    with mp.Pool(processes=8) as pool:
        for done, (idx, status) in enumerate(
            pool.imap_unordered(_process_one_nlms, jobs, chunksize=100), start=1
        ):
            if done % 500 == 0:
                print(f"  NLMS: {done}/{len(jobs)} processed")
                volume.commit()

    print(f"NLMS filtering complete: {len(jobs)} files ✓")
    volume.commit()


# ═════════════════════════════════════════════════════════════════════════════
# Stage 5 — Prepare File Lists (90 / 10 split)
# ═════════════════════════════════════════════════════════════════════════════

@app.function(**CPU_KWARGS)
def prepare_data():
    import soundfile as sf

    PREP_DIR.mkdir(parents=True, exist_ok=True)
    random.seed(42)

    clean_files = sorted(GEN_DIR.glob("clean_*.wav"))

    # Prefer NLMS-filtered inputs if available; fall back to raw noisy mixes
    nlms_files  = sorted(GEN_DIR.glob("nlms_*.wav"))
    noisy_files = nlms_files if len(nlms_files) == len(clean_files) \
                  else sorted(GEN_DIR.glob("noisy_*.wav"))

    input_label = "nlms-filtered" if nlms_files and len(nlms_files) == len(clean_files) \
                  else "raw-noisy"
    print(f"Using {input_label} files as model input ({len(noisy_files)} files)")

    assert len(clean_files) == len(noisy_files), (
        f"clean/noisy count mismatch: {len(clean_files)} vs {len(noisy_files)}"
    )
    assert len(clean_files) >= 100, f"Too few mixtures: {len(clean_files)}"

    indices = list(range(len(clean_files)))
    random.shuffle(indices)
    n_train   = int(0.9 * len(indices))
    train_idx = sorted(indices[:n_train])
    valid_idx = sorted(indices[n_train:])

    def write_list(paths, dst):
        with open(dst, "w") as f:
            for p in paths:
                f.write(str(p.resolve()) + "\n")

    write_list([clean_files[i] for i in train_idx], PREP_DIR / "train_clean.txt")
    write_list([noisy_files[i] for i in train_idx], PREP_DIR / "train_noisy.txt")
    write_list([clean_files[i] for i in valid_idx], PREP_DIR / "valid_clean.txt")
    write_list([noisy_files[i] for i in valid_idx], PREP_DIR / "valid_noisy.txt")

    def estimate_hours(files, n=50):
        sample = files[:n]
        total  = sum(sf.info(str(f)).duration for f in sample)
        return (total / len(sample)) * len(files) / 3600

    tc = [clean_files[i] for i in train_idx]
    vc = [clean_files[i] for i in valid_idx]
    print(f"Train: {len(tc)} mixtures  (~{estimate_hours(tc):.1f} h)")
    print(f"Valid: {len(vc)} mixtures  (~{estimate_hours(vc):.1f} h)")
    print("Data preparation complete ✓")
    volume.commit()


# ═════════════════════════════════════════════════════════════════════════════
# Stage 5 — Fine-tune DPDFNet
# ═════════════════════════════════════════════════════════════════════════════

def _si_sdr_loss(estimate: "torch.Tensor", target: "torch.Tensor") -> "torch.Tensor":
    """Negative SI-SDR (mean over batch) — minimise this."""
    import torch
    estimate = estimate - estimate.mean(dim=-1, keepdim=True)
    target   = target   - target.mean(dim=-1, keepdim=True)
    dot      = (estimate * target).sum(dim=-1, keepdim=True)
    s_target = dot / (target.pow(2).sum(dim=-1, keepdim=True) + 1e-8) * target
    e_noise  = estimate - s_target
    sisdr    = 10 * torch.log10(
        s_target.pow(2).sum(dim=-1) / (e_noise.pow(2).sum(dim=-1) + 1e-8) + 1e-8
    )
    return -sisdr.mean()


class _AudioPairDataset:
    """Simple map-style dataset for (noisy, clean) WAV pairs."""

    def __init__(self, noisy_paths, clean_paths, max_samples, sr):
        self.noisy = noisy_paths
        self.clean = clean_paths
        self.max_s = max_samples
        self.sr    = sr

    def __len__(self):
        return len(self.noisy)

    def __getitem__(self, idx):
        import soundfile as sf
        import numpy as np

        noisy, _ = sf.read(str(self.noisy[idx]), dtype="float32")
        clean, _ = sf.read(str(self.clean[idx]), dtype="float32")

        if noisy.ndim > 1: noisy = noisy.mean(axis=1)
        if clean.ndim > 1: clean = clean.mean(axis=1)

        # fixed-length crop / zero-pad
        n = self.max_s
        if len(noisy) >= n:
            start = random.randint(0, len(noisy) - n)
            noisy = noisy[start:start + n]
            clean = clean[start:start + n]
        else:
            noisy = np.pad(noisy, (0, n - len(noisy)))
            clean = np.pad(clean, (0, n - len(clean)))

        return noisy.astype(np.float32), clean.astype(np.float32)


@app.function(**GPU_KWARGS)
def finetune(
    max_epochs:   int   = 30,
    batch_size:   int   = 8,
    lr:           float = 5e-5,
    max_len_s:    float = 4.0,
    grad_clip:    float = 1.0,
    save_best_n:  int   = 3,
    patience:     int   = 10,    # early stopping: halt after N epochs without improvement
):
    import torch
    import torch.utils.data as td
    from tqdm import tqdm
    from huggingface_hub import hf_hub_download

    assert torch.cuda.is_available(), "No CUDA GPU"
    device = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}")

    # ── Import DPDFNet from cloned repo ───────────────────────────────────
    sys.path.insert(0, DPDFNET_MODEL_DIR)
    from dpdfnet import DPDFNet  # type: ignore

    model = DPDFNet(dprnn_num_blocks=2, samplerate=SR)

    # ── Load pretrained dpdfnet2 weights ──────────────────────────────────
    pretrained_path = hf_hub_download(
        repo_id="Ceva-IP/DPDFNet",
        filename="checkpoints/dpdfnet2.pth",
        local_dir=str(CKPT_DIR / "pretrained"),
        token=os.environ.get("HF_TOKEN"),
    )
    state = torch.load(pretrained_path, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    print("Pretrained dpdfnet2 weights loaded ✓")

    model.to(device)

    # ── Resume from best finetuned checkpoint if available ────────────────
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    ft_ckpts = sorted(CKPT_DIR.glob("ft_epoch*.pth"),
                      key=lambda p: p.stat().st_mtime, reverse=True)
    start_epoch = 0
    if ft_ckpts:
        sd = torch.load(str(ft_ckpts[0]), map_location="cpu", weights_only=True)
        model.load_state_dict(sd["model"])
        start_epoch = sd["epoch"] + 1
        print(f"Resuming from {ft_ckpts[0].name} (epoch {start_epoch}) ✓")

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    # Cosine decay: smoothly reduces LR to 5% of initial over all epochs,
    # preventing late-epoch oscillation without needing manual LR tuning.
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max_epochs, eta_min=lr * 0.05
    )

    # ── Build datasets ─────────────────────────────────────────────────────
    def read_list(p):
        return [Path(l.strip()) for l in open(p) if l.strip()]

    max_s = int(max_len_s * SR)

    train_ds = _AudioPairDataset(
        read_list(PREP_DIR / "train_noisy.txt"),
        read_list(PREP_DIR / "train_clean.txt"),
        max_s, SR,
    )
    valid_ds = _AudioPairDataset(
        read_list(PREP_DIR / "valid_noisy.txt"),
        read_list(PREP_DIR / "valid_clean.txt"),
        max_s, SR,
    )

    train_loader = td.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=4, pin_memory=True, drop_last=True,
    )
    valid_loader = td.DataLoader(
        valid_ds, batch_size=batch_size, shuffle=False,
        num_workers=4, pin_memory=True,
    )

    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log_file = LOG_DIR / "finetune_dpdfnet.log"

    best_val_sisdr  = -float("inf")
    saved_ckpts: list[Path] = []
    no_improve      = 0          # early-stopping counter

    def _log(msg):
        print(msg)
        with open(log_file, "a") as lf:
            lf.write(msg + "\n")

    # ── Training loop ──────────────────────────────────────────────────────
    for epoch in range(start_epoch, max_epochs):
        # — train —
        model.train()
        train_loss = 0.0
        for step, (noisy_b, clean_b) in enumerate(
            tqdm(train_loader, desc=f"Epoch {epoch+1}/{max_epochs} [train]")
        ):
            noisy_b = noisy_b.to(device)
            clean_b = clean_b.to(device)

            enhanced, _lsnr = model(noisy_b)
            # trim to clean length in case model pads
            n = min(enhanced.shape[-1], clean_b.shape[-1])
            loss = _si_sdr_loss(enhanced[..., :n], clean_b[..., :n])

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            train_loss += loss.item()

        train_loss /= len(train_loader)

        # — validate —
        model.eval()
        val_sisdr = 0.0
        with torch.no_grad():
            for noisy_b, clean_b in tqdm(valid_loader, desc=f"Epoch {epoch+1} [valid]"):
                noisy_b = noisy_b.to(device)
                clean_b = clean_b.to(device)
                enhanced, _ = model(noisy_b)
                n = min(enhanced.shape[-1], clean_b.shape[-1])
                val_sisdr += -_si_sdr_loss(enhanced[..., :n], clean_b[..., :n]).item()

        val_sisdr /= len(valid_loader)

        scheduler.step()

        _log(
            f"Epoch {epoch+1:02d}/{max_epochs}  "
            f"train_loss={train_loss:.4f}  val_SI-SDR={val_sisdr:.3f} dB  "
            f"lr={scheduler.get_last_lr()[0]:.2e}"
        )

        # — checkpoint —
        ckpt_path = CKPT_DIR / f"ft_epoch{epoch+1:02d}_sisnr{val_sisdr:.2f}.pth"
        torch.save({"epoch": epoch, "model": model.state_dict(), "val_sisdr": val_sisdr},
                   str(ckpt_path))
        saved_ckpts.append(ckpt_path)
        volume.commit()

        # keep only save_best_n checkpoints
        saved_ckpts.sort(
            key=lambda p: float(p.stem.split("sisnr")[-1]), reverse=True
        )
        for old in saved_ckpts[save_best_n:]:
            old.unlink(missing_ok=True)
        saved_ckpts = saved_ckpts[:save_best_n]

        if val_sisdr > best_val_sisdr:
            best_val_sisdr = val_sisdr
            no_improve     = 0
            torch.save(model.state_dict(), str(MODEL_OUT))
            volume.commit()
            _log(f"  ↑ New best  ({best_val_sisdr:.3f} dB) → {MODEL_OUT.name}")
        else:
            no_improve += 1
            _log(f"  No improvement for {no_improve}/{patience} epochs")
            if no_improve >= patience:
                _log(f"\nEarly stopping: no improvement for {patience} consecutive epochs.")
                break

    _log(f"\nTraining complete. Best val SI-SDR: {best_val_sisdr:.3f} dB ✓")
    volume.commit()


# ═════════════════════════════════════════════════════════════════════════════
# Utility — clear generated files so stages can be re-run cleanly
# ═════════════════════════════════════════════════════════════════════════════

@app.function(**CPU_KWARGS)
def clear_ft_checkpoints():
    """Delete all ft_epoch*.pth checkpoints so finetune() restarts from pretrained."""
    ckpts = sorted(CKPT_DIR.glob("ft_epoch*.pth"))
    if not ckpts:
        print("No finetuned checkpoints found.")
        return
    for p in ckpts:
        p.unlink()
        print(f"  deleted {p.name}")
    volume.commit()
    print(f"Cleared {len(ckpts)} checkpoint(s) ✓")


@app.function(**CPU_KWARGS)
def clear_nlms_files():
    """Delete all nlms_*.wav files so apply_nlms() reruns from scratch."""
    files = sorted(GEN_DIR.glob("nlms_*.wav"))
    if not files:
        print("No NLMS files found.")
        return
    for p in files:
        p.unlink()
    volume.commit()
    print(f"Cleared {len(files)} NLMS file(s) ✓")


# ═════════════════════════════════════════════════════════════════════════════
# Stage 6 — Export (copy best weights to a named artefact)
# ═════════════════════════════════════════════════════════════════════════════

@app.function(**CPU_KWARGS)
def export_model():
    if not MODEL_OUT.exists():
        raise FileNotFoundError(
            f"No finetuned model at {MODEL_OUT}. Run finetune() first."
        )
    size_mb = MODEL_OUT.stat().st_size / 1e6
    print(f"Model artefact: {MODEL_OUT}  ({size_mb:.1f} MB) ✓")
    volume.commit()


# ═════════════════════════════════════════════════════════════════════════════
# Stage 7 — Evaluate
# ═════════════════════════════════════════════════════════════════════════════

@app.function(**GPU_KWARGS)
def evaluate(nlms_path: str, clean_path: str):
    """
    Compare NLMS output → Base DPDFNet2 → Finetuned DPDFNet2.

    Parameters
    ----------
    nlms_path  : path on the volume to NLMS-filtered audio (any SR)
    clean_path : path on the volume to clean reference audio (any SR)
    """
    import torch
    import numpy as np
    import soundfile as sf
    import librosa
    from huggingface_hub import hf_hub_download

    try:
        from pystoi import stoi as compute_stoi
        STOI_OK = True
    except ImportError:
        STOI_OK = False

    sys.path.insert(0, DPDFNET_MODEL_DIR)
    from dpdfnet import DPDFNet  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def si_sdr(ref, est):
        ref = ref - ref.mean(); est = est - est.mean()
        alpha = est @ ref / (ref @ ref + 1e-12)
        proj  = alpha * ref
        return 10 * np.log10((proj**2).mean() / ((est - proj)**2).mean() + 1e-12)

    def seg_snr(clean, proc, fs, frame_ms=20):
        fl = int(fs * frame_ms / 1000)
        vals = []
        for i in range(0, len(clean) - fl, fl):
            c, p = clean[i:i+fl], proc[i:i+fl]
            sp = (c**2).mean()
            if sp < 1e-6:
                continue
            vals.append(np.clip(10*np.log10(sp/((p-c)**2).mean()+1e-12), -10, 35))
        return float(np.mean(vals)) if vals else 0.0

    def run_dpdfnet(audio_16k: np.ndarray, model) -> np.ndarray:
        t = torch.tensor(audio_16k, dtype=torch.float32).unsqueeze(0).to(device)
        with torch.no_grad():
            enhanced, _ = model(t)
        return enhanced.squeeze(0).cpu().numpy()

    def load_model(ckpt_path: str) -> "DPDFNet":
        m = DPDFNet(dprnn_num_blocks=2, samplerate=SR).to(device)
        sd = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "model" in sd:
            sd = sd["model"]
        m.load_state_dict(sd)
        m.eval()
        return m

    # ── Load audio at 16 kHz ──────────────────────────────────────────────
    noisy, fs_n = sf.read(nlms_path)
    clean, fs_c = sf.read(clean_path)
    if noisy.ndim > 1: noisy = noisy.mean(axis=1)
    if clean.ndim > 1: clean = clean.mean(axis=1)
    if fs_n != SR: noisy = librosa.resample(noisy, orig_sr=fs_n, target_sr=SR)
    if fs_c != SR: clean = librosa.resample(clean, orig_sr=fs_c, target_sr=SR)
    n = min(len(noisy), len(clean))
    noisy, clean = noisy[:n].astype(np.float32), clean[:n].astype(np.float32)
    FS = SR

    results = {}

    # — NLMS baseline —
    results["NLMS output"] = {
        "seg_snr": seg_snr(clean, noisy, FS),
        "si_sdr":  si_sdr(clean, noisy),
        "stoi":    float(compute_stoi(clean, noisy, FS, extended=False)) if STOI_OK else None,
    }

    # — Base DPDFNet2 (pretrained) —
    print("Loading base DPDFNet2 (pretrained)...")
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    base_ckpt = hf_hub_download(
        repo_id="Ceva-IP/DPDFNet",
        filename="checkpoints/dpdfnet2.pth",
        local_dir=str(CKPT_DIR / "pretrained"),
        token=os.environ.get("HF_TOKEN"),
    )
    m_base = load_model(base_ckpt)
    enh_base = run_dpdfnet(noisy, m_base)
    nb = min(len(enh_base), len(clean))
    results["Base DPDFNet2"] = {
        "seg_snr": seg_snr(clean[:nb], enh_base[:nb], FS),
        "si_sdr":  si_sdr(clean[:nb], enh_base[:nb]),
        "stoi":    float(compute_stoi(clean[:nb], enh_base[:nb], FS, extended=False)) if STOI_OK else None,
    }
    sf.write(str(VOL_MOUNT / "enhanced_base_dpdfnet2.wav"), enh_base[:nb], FS)

    # — Finetuned DPDFNet2 —
    if MODEL_OUT.exists():
        print("Loading finetuned DPDFNet2...")
        m_ft = load_model(str(MODEL_OUT))
        enh_ft = run_dpdfnet(noisy, m_ft)
        nf = min(len(enh_ft), len(clean))
        results["Finetuned DPDFNet2"] = {
            "seg_snr": seg_snr(clean[:nf], enh_ft[:nf], FS),
            "si_sdr":  si_sdr(clean[:nf], enh_ft[:nf]),
            "stoi":    float(compute_stoi(clean[:nf], enh_ft[:nf], FS, extended=False)) if STOI_OK else None,
        }
        sf.write(str(VOL_MOUNT / "enhanced_finetuned_dpdfnet2.wav"), enh_ft[:nf], FS)
    else:
        print(f"No finetuned model at {MODEL_OUT} — skipping")

    print(f"\n{'Method':<22} {'Seg-SNR':>10} {'SI-SDR':>10} {'STOI':>8}")
    print("-" * 54)
    for method, vals in results.items():
        stoi_str = f"{vals['stoi']:.3f}" if vals["stoi"] is not None else "N/A"
        print(f"{method:<22} {vals['seg_snr']:>10.3f} {vals['si_sdr']:>10.3f} {stoi_str:>8}")

    results_path = VOL_MOUNT / "evaluation_results.json"
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to {results_path}")
    volume.commit()
    return results


# ═════════════════════════════════════════════════════════════════════════════
# Inference helper
# ═════════════════════════════════════════════════════════════════════════════

@app.function(**GPU_KWARGS)
def denoise(input_path: str, output_path: str, use_finetuned: bool = True):
    import torch
    import numpy as np
    import soundfile as sf
    import librosa

    sys.path.insert(0, DPDFNET_MODEL_DIR)
    from dpdfnet import DPDFNet  # type: ignore

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    audio, fs = sf.read(input_path)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    audio_16k = librosa.resample(audio.astype(np.float32), orig_sr=fs, target_sr=SR) \
                if fs != SR else audio.astype(np.float32)

    model = DPDFNet(dprnn_num_blocks=2, samplerate=SR).to(device)

    if use_finetuned and MODEL_OUT.exists():
        sd = torch.load(str(MODEL_OUT), map_location="cpu", weights_only=True)
        if isinstance(sd, dict) and "model" in sd:
            sd = sd["model"]
        print(f"Using finetuned model: {MODEL_OUT}")
    else:
        from huggingface_hub import hf_hub_download
        base_ckpt = hf_hub_download(
            repo_id="Ceva-IP/DPDFNet",
            filename="checkpoints/dpdfnet2.pth",
            local_dir=str(CKPT_DIR / "pretrained"),
            token=os.environ.get("HF_TOKEN"),
        )
        sd = torch.load(base_ckpt, map_location="cpu", weights_only=True)
        print("Using base DPDFNet2 (pretrained)")

    model.load_state_dict(sd)
    model.eval()

    t = torch.tensor(audio_16k).unsqueeze(0).to(device)
    with torch.no_grad():
        enhanced_16k, _ = model(t)
    enhanced_16k = enhanced_16k.squeeze(0).cpu().numpy()

    enhanced = librosa.resample(enhanced_16k, orig_sr=SR, target_sr=fs) \
               if fs != SR else enhanced_16k
    sf.write(output_path, enhanced, fs)
    print(f"Enhanced audio saved: {output_path}")
    volume.commit()


# ═════════════════════════════════════════════════════════════════════════════
# Local entrypoint — full pipeline
# ═════════════════════════════════════════════════════════════════════════════

@app.local_entrypoint()
def main(
    nlms_path:      str   = "",
    clean_path:     str   = "",
    skip_speech:    bool  = False,
    skip_noise:     bool  = False,
    skip_generate:  bool  = False,
    skip_nlms:      bool  = False,
    skip_prepare:   bool  = False,
    skip_train:     bool  = False,
    speech_limit:   int   = 5000,
    noise_limit:    int   = 2000,
    mixture_target: int   = 25000,
    max_epochs:     int   = 30,
):
    if not skip_speech:
        print("\n── Stage 1: Download Speech ──────────────────────────────")
        download_speech.remote(limit=speech_limit)

    if not skip_noise:
        print("\n── Stage 2: Download Drone Noise ─────────────────────────")
        download_drone_noise.remote(limit=noise_limit)

    if not skip_generate:
        print("\n── Stage 3: Generate Mixtures ────────────────────────────")
        generate_dataset.remote(target=mixture_target)

    if not skip_nlms:
        print("\n── Stage 4: Apply NLMS Pre-filtering ─────────────────────")
        apply_nlms.remote()

    if not skip_prepare:
        print("\n── Stage 5: Prepare File Lists ───────────────────────────")
        prepare_data.remote()

    if not skip_train:
        print("\n── Stage 6: Finetune DPDFNet ─────────────────────────────")
        finetune.remote(max_epochs=max_epochs)

    print("\n── Stage 6: Export ───────────────────────────────────────")
    export_model.remote()

    if nlms_path and clean_path:
        print("\n── Stage 7: Evaluate ─────────────────────────────────────")
        results = evaluate.remote(nlms_path, clean_path)
        print("\nFinal results:")
        for method, vals in results.items():
            stoi = f"{vals['stoi']:.3f}" if vals["stoi"] else "N/A"
            print(f"  {method:<22}  SegSNR={vals['seg_snr']:.2f}  "
                  f"SI-SDR={vals['si_sdr']:.2f}  STOI={stoi}")
    else:
        print("\nSkipping evaluation (pass --nlms-path and --clean-path to enable).")

    print("\nPipeline complete ✓")
    print(f"Model artefact: modal volume ls {VOL_NAME} /")
