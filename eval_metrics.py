"""Reference-free metrics for drone captures -> metrics/ folder.

For each <stem>_noisy.wav (stereo: L = main mic, R = ref mic) it builds the
variants below and scores them. No clean reference exists for real drone
audio, so only non-intrusive metrics are used:

  rms_dbfs / peak_dbfs   level
  noise_floor_dbfs       10th-percentile 20 ms frame level (quietest frames)
  dyn_range_db           90th - 10th percentile frame level (speech over floor)
  dnsmos_sig/bak/ovr     DNSMOS P.835 (local ONNX in .dnsmos_cache/), 1-5

Variants: noisy (main mic), dsp (FBLMS+notch+post-filter only),
dpdfnet_only (AI on the noisy main mic), plus any existing
<stem>_noisy_final.wav (old DSP+AI chain), <stem>_noisy_reuse.wav (RE-USE),
and <stem>_noisy_clearvoice.wav if present. Use --clearvoice to also run the
ClearVoice backup (needs the clearvoice install).

    python eval_metrics.py                       # all capture_*_noisy.wav
    python eval_metrics.py capture_X_noisy.wav --clearvoice
Outputs: metrics/metrics.json, metrics/metrics.csv, metrics/summary.png
"""

import argparse
import csv
import glob
import json
import os
import sys
import time

import numpy as np
from scipy.io import wavfile

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "metrics")
DNSMOS_ONNX = os.path.join(HERE, ".dnsmos_cache", "sig_bak_ovr.onnx")
FS = 16000
DNSMOS_LEN = 144160  # 9.01 s


def read_channels(path):
    fs, d = wavfile.read(path)
    if d.ndim == 1:
        d = d[:, None]
    if np.issubdtype(d.dtype, np.integer):
        d = d.astype(np.float64) / float(np.iinfo(d.dtype).max + 1)
    else:
        d = d.astype(np.float64)
    assert fs == FS, f"{path}: expected 16 kHz, got {fs}"
    return [d[:, i] for i in range(d.shape[1])]


def frame_db(x, n=320):
    k = len(x) // n
    if k == 0:
        return np.array([-120.0])
    f = x[:k * n].reshape(k, n)
    return 10 * np.log10(np.mean(f ** 2, axis=1) + 1e-12)


def basic(x):
    fd = frame_db(x)
    p10, p90 = np.percentile(fd, [10, 90])
    return {
        "rms_dbfs": float(10 * np.log10(np.mean(x ** 2) + 1e-12)),
        "peak_dbfs": float(20 * np.log10(np.max(np.abs(x)) + 1e-12)),
        "noise_floor_dbfs": float(p10),
        "dyn_range_db": float(p90 - p10),
    }


_sess = None


def dnsmos(x):
    """DNSMOS P.835 (sig, bak, ovr); mean over 9.01 s windows, 1 s hop."""
    global _sess
    if not os.path.isfile(DNSMOS_ONNX):
        return None
    import onnxruntime as ort
    if _sess is None:
        _sess = ort.InferenceSession(DNSMOS_ONNX,
                                     providers=["CPUExecutionProvider"])
    x = np.asarray(x, dtype=np.float32)
    while len(x) < DNSMOS_LEN:
        x = np.concatenate([x, x])
    hop = FS
    n = int(np.floor(len(x) / FS) - DNSMOS_LEN / FS) + 1
    n = max(n, 1)
    seg = [x[i * hop:i * hop + DNSMOS_LEN] for i in range(n)
           if i * hop + DNSMOS_LEN <= len(x)] or [x[:DNSMOS_LEN]]
    raw = _sess.run(None, {_sess.get_inputs()[0].name: np.stack(seg)})[0]
    p_sig = np.poly1d([-0.08397278, 1.22083953, 0.00524391])
    p_bak = np.poly1d([-0.13166888, 1.60915514, -0.39604546])
    p_ovr = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
    sig, bak, ovr = (p_sig(raw[:, 0]), p_bak(raw[:, 1]), p_ovr(raw[:, 2]))
    return {"dnsmos_sig": float(sig.mean()), "dnsmos_bak": float(bak.mean()),
            "dnsmos_ovr": float(ovr.mean())}


def score(x):
    m = basic(x)
    d = dnsmos(x)
    if d:
        m.update(d)
    return m


def build_variants(path, use_clearvoice):
    import dsp_advanced as A
    import ai_postfilter as AI
    chans = read_channels(path)
    main = chans[0]
    ref = chans[1] if len(chans) > 1 else None
    out = {"noisy": (main, "main mic (ch0), unprocessed")}
    res = A.run_advanced_pipeline(main, ref, fs=FS)
    out["dsp"] = (np.asarray(res["stages"]["dsp_out"]), "DSP only")
    y, info = AI.enhance_with_ai(main, FS)
    out["dpdfnet_only"] = (np.asarray(y), info)
    stem = path[:-4]
    for suffix, name, desc in (("_final", "old_dsp_plus_ai",
                                "previous chain: DSP then AI"),
                               ("_reuse", "reuse",
                                "NVIDIA RE-USE (audio.cpp) on DSP output"),
                               ("_clearvoice", "clearvoice",
                                "ClearerVoice backup")):
        p = stem + suffix + ".wav"
        if os.path.isfile(p):
            out[name] = (read_channels(p)[0], os.path.basename(p))
    if use_clearvoice and "clearvoice" not in out:
        y, info = AI.enhance_with_ai(main, FS, prefer="clearvoice")
        if "bypassed" in info:
            print("  clearvoice unavailable:", info[:160])
        else:
            out["clearvoice"] = (np.asarray(y), info)
    return out


def main_cli(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="*")
    ap.add_argument("--clearvoice", action="store_true")
    args = ap.parse_args(argv)
    files = args.files or sorted(glob.glob(
        os.path.join(HERE, "capture_*_noisy.wav")))
    os.makedirs(OUT_DIR, exist_ok=True)
    rows, report = [], {"generated": time.strftime("%Y-%m-%d %H:%M:%S"),
                        "note": "reference-free metrics; DNSMOS P.835 local "
                                "ONNX; higher MOS / lower noise floor = "
                                "better", "captures": {}}
    for f in files:
        name = os.path.basename(f)
        print(f"== {name}")
        variants = build_variants(f, args.clearvoice)
        base = None
        cap = {}
        for vname, (x, desc) in variants.items():
            m = score(x)
            if vname == "noisy":
                base = m
            cap[vname] = {"description": desc, **m}
            print(f"  {vname:14s} " + " ".join(
                f"{k}={v:.2f}" for k, v in m.items()))
        for vname, m in cap.items():
            if base:
                for k in ("noise_floor_dbfs", "dnsmos_sig", "dnsmos_bak",
                          "dnsmos_ovr"):
                    if k in m and k in base:
                        m["delta_" + k] = m[k] - base[k]
            rows.append({"capture": name, "variant": vname,
                         **{k: (round(v, 3) if isinstance(v, float) else v)
                            for k, v in m.items()}})
        report["captures"][name] = cap
    with open(os.path.join(OUT_DIR, "metrics.json"), "w") as fh:
        json.dump(report, fh, indent=2)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(os.path.join(OUT_DIR, "metrics.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        caps = list(report["captures"].items())
        fig, axs = plt.subplots(len(caps), 2, figsize=(11, 3.4 * len(caps)),
                                squeeze=False)
        for i, (cname, cap) in enumerate(caps):
            v = list(cap)
            axs[i][0].bar(v, [cap[k]["noise_floor_dbfs"] for k in v])
            axs[i][0].set_title(f"{cname}: noise floor (dBFS, lower = quieter)",
                                fontsize=9)
            if all("dnsmos_ovr" in cap[k] for k in v):
                axs[i][1].bar(v, [cap[k]["dnsmos_ovr"] for k in v],
                              color="tab:green")
                axs[i][1].set_title("DNSMOS OVRL (higher = better)", fontsize=9)
            for ax in axs[i]:
                ax.tick_params(axis="x", labelrotation=30, labelsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "summary.png"), dpi=110)
    except Exception as ex:  # noqa: BLE001
        print("plot skipped:", ex)
    print(f"Saved metrics to {OUT_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main_cli())
