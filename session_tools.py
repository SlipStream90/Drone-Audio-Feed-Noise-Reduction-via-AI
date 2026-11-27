"""Session tooling: batch folder processing -> CSV, JSON parameter presets
(one profile per airframe), and per-session PDF reports. Pure stdlib +
numpy + matplotlib (PdfPages) — no new dependencies.
"""

import csv
import json
import os
import time

import numpy as np

DEFAULT_PROFILES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "profiles")


def default_opts():
    """Factory defaults for the full pipeline option set."""
    return {
        "use_nlms": True,
        "taps": 1024, "block": 256,
        "mu_min": 0.01, "mu_max": 0.3, "vss": True,
        "dtd": "geigel",           # "geigel" | "coherence" | "off"
        "wind_freeze": True, "wind_ratio": 0.93,
        "notch_freqs": [1450, 1550, 3000],
        "postfilter": "specsub",   # "specsub" | "wiener"
        "hf_gain_db": 3.0,
        "input_gain_db": 0.0,
        "use_ai": True, "ai_prefer": "reuse_after_dsp",  # DSP, then RE-USE
    }


def _parse_notch_freqs(value):
    """Accept list/tuple/comma-string; fall back to default on garbage."""
    if isinstance(value, str):
        value = value.split(",")
    try:
        freqs = [int(float(x)) for x in (value or [])]
        freqs = [f for f in freqs if 0 < f < 8000]
        return tuple(freqs) if freqs else tuple(default_opts()["notch_freqs"])
    except (TypeError, ValueError):
        return tuple(default_opts()["notch_freqs"])


def clean_opts(opts):
    """Coerce a preset dict to valid types (JSON stores tuples as lists)."""
    o = default_opts()
    if isinstance(opts, dict):
        o.update(opts)
    o["notch_freqs"] = _parse_notch_freqs(o.get("notch_freqs"))
    o["notch_qs"] = tuple(30 if f < 2000 else 40 for f in o["notch_freqs"])
    try:
        o["taps"] = max(64, int(o.get("taps", 1024)))
    except (TypeError, ValueError):
        o["taps"] = 1024
    try:
        o["block"] = max(1, int(o.get("block", 256)))
    except (TypeError, ValueError):
        o["block"] = 256
    for k in ("mu_min", "mu_max", "hf_gain_db", "input_gain_db",
              "wind_ratio"):
        try:
            o[k] = float(o.get(k, default_opts()[k]))
        except (TypeError, ValueError):
            o[k] = default_opts()[k]
    for k in ("use_nlms", "vss", "wind_freeze", "use_ai"):
        o[k] = bool(o.get(k, default_opts()[k]))
    if o.get("dtd") not in ("geigel", "coherence", "off"):
        o["dtd"] = "geigel"
    if o.get("postfilter") not in ("specsub", "wiener"):
        o["postfilter"] = "specsub"
    if o.get("ai_prefer") not in ("auto", "torch", "finetuned_onnx",
                                  "onnx_base", "clearvoice", "reuse",
                                  "reuse_after_dsp"):
        o["ai_prefer"] = "auto"
    return o

# ---------------------------------------------------------------------------
# presets


def list_presets(profiles_dir=DEFAULT_PROFILES_DIR):
    if not os.path.isdir(profiles_dir):
        return []
    return sorted(f[:-5] for f in os.listdir(profiles_dir)
                  if f.endswith(".json"))


def save_preset(name, opts, profiles_dir=DEFAULT_PROFILES_DIR):
    os.makedirs(profiles_dir, exist_ok=True)
    safe = "".join(c for c in name if c.isalnum() or c in ("-", "_", " "))
    safe = safe.strip().replace(" ", "_") or "profile"
    path = os.path.join(profiles_dir, safe + ".json")
    with open(path, "w") as f:
        json.dump(clean_opts(opts), f, indent=2)
    return path


def load_preset(name, profiles_dir=DEFAULT_PROFILES_DIR):
    with open(os.path.join(profiles_dir, name + ".json")) as f:
        return clean_opts(json.load(f))


def delete_preset(name, profiles_dir=DEFAULT_PROFILES_DIR):
    p = os.path.join(profiles_dir, name + ".json")
    if os.path.isfile(p):
        os.remove(p)
        return True
    return False

# ---------------------------------------------------------------------------
# batch mode


def run_batch(input_dir, output_dir, opts, progress_cb=None):
    """Process every .wav in input_dir. Stereo file = main+ref 2-mic,
    mono = single-mic. A `clean/` subfolder holding same-named files
    enables full reference metrics; otherwise level metrics are written.
    Emits enhanced wavs + one metrics.csv. Returns list of row dicts."""
    import dsp_pipeline as D
    import dsp_advanced as A
    import ai_postfilter as AI

    opts = clean_opts(opts)
    os.makedirs(output_dir, exist_ok=True)
    files = sorted(f for f in os.listdir(input_dir)
                   if f.lower().endswith(".wav"))
    if not files:
        raise FileNotFoundError(f"No .wav files in {input_dir}")
    clean_dir = os.path.join(input_dir, "clean")

    rows = []
    for i, fn in enumerate(files):
        t0 = time.time()
        main, fs = D.load_wav(os.path.join(input_dir, fn), D.FS)
        ref, clean = None, None
        mode = "single-mic"
        # stereo file -> split channels
        try:
            import soundfile as sf
            raw, _ = sf.read(os.path.join(input_dir, fn), dtype="float32")
            if getattr(raw, "ndim", 1) > 1 and raw.shape[1] == 2:
                main = np.asarray(raw[:, 0], dtype=np.float64)
                ref = np.asarray(raw[:, 1], dtype=np.float64)
                mode = "stereo-2mic"
        except ImportError:
            pass
        cp = os.path.join(clean_dir, fn)
        if os.path.isfile(cp):
            clean, _ = D.load_wav(cp, D.FS)
            n = min(len(main), len(clean))
            main, clean = main[:n], clean[:n]
            if ref is not None:
                ref = ref[:n]

        dsp_kw = {k: opts[k] for k in
                  ("use_nlms", "notch_freqs", "notch_qs", "postfilter",
                   "hf_gain_db", "input_gain_db") if k in opts}
        dsp_kw.update({k: opts[k] for k in
                       ("taps", "block", "mu_min", "mu_max", "vss",
                        "dtd", "wind_freeze", "wind_ratio")})
        dsp_kw["dtd_thresh"] = (2.0 if opts["dtd"] == "geigel" else 0.8)
        res = A.run_advanced_pipeline(main, ref, fs=fs, **dsp_kw)
        stages = res["stages"]
        ai_info = "AI disabled"
        if opts["use_ai"]:
            enh, ai_info = AI.enhance_stages(stages, fs,
                                            prefer=opts["ai_prefer"])
            stages["ai_out"] = np.asarray(enh, dtype=np.float64)
        final = stages.get("ai_out", stages["dsp_out"])
        D.save_wav(os.path.join(output_dir, fn.rsplit(".", 1)[0]
                                + "_enhanced.wav"), final, fs)

        def rms(x):
            return float(20 * np.log10(float(np.sqrt(np.mean(
                np.asarray(x) ** 2))) + 1e-12))

        row = {"file": fn, "seconds": round(len(main) / fs, 2),
               "mode": mode, "dtd": opts["dtd"],
               "postfilter": opts["postfilter"],
               "ai": ai_info[:80],
               "in_dBFS": round(rms(main), 2),
               "out_dBFS": round(rms(final), 2),
               "reduction_dB": round(rms(main) - rms(final), 2),
               "runtime_s": round(time.time() - t0, 1)}
        if clean is not None:
            for key in ("noisy", "nlms", "dsp_out", "ai_out"):
                if key in stages:
                    m = D.compute_metrics(clean, stages[key][:len(clean)])
                    row[f"{key}_segSNR"] = (round(m["seg_snr_db"], 2)
                                            if isinstance(m["seg_snr_db"],
                                                          float) else "")
                    stoi = m.get("stoi")
                    row[f"{key}_STOI"] = (round(stoi, 3)
                                         if isinstance(stoi, float) else "")
        rows.append(row)
        if progress_cb is not None:
            progress_cb(f"batch {i + 1}/{len(files)}: {fn}",
                        (i + 1) / len(files))

    csv_path = os.path.join(output_dir, "metrics.csv")
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return rows, csv_path

# ---------------------------------------------------------------------------
# PDF report (matplotlib only)


def make_pdf_report(session_dir, out_name="report.pdf"):
    """Build a per-session PDF from metrics.json + the PNGs on disk."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    meta_path = os.path.join(session_dir, "metrics.json")
    if not os.path.isfile(meta_path):
        raise FileNotFoundError(f"metrics.json not found in {session_dir}")
    with open(meta_path) as f:
        meta = json.load(f)
    metrics = meta.get("metrics", {})
    pngs = sorted(f for f in os.listdir(session_dir) if f.endswith(".png"))
    out = os.path.join(session_dir, out_name)

    def text_page(title, lines):
        fig = Figure(figsize=(8.27, 11.69))
        ax = fig.subplots(1, 1)
        ax.axis("off")
        ax.set_title(title, fontsize=16, fontweight="bold", loc="left",
                     pad=20)
        ax.text(0.02, 0.95, "\n".join(lines), transform=ax.transAxes,
                fontsize=8.5, family="monospace", va="top", ha="left")
        return fig

    cover = [
        f"source : {meta.get('source', '?')}",
        f"ai     : {meta.get('ai', '?')}",
        "",
        "pipeline:",
    ] + [f"  - {n}" for n in meta.get("notes", [])]
    full = metrics.get("full", {})
    if full:
        cover += ["", "metrics (vs clean reference):"]
        keys = list(full.keys())
        head = f"  {'stage':10s} {'segSNR':>8s} {'SI-SDR':>8s} {'STOI':>7s}"
        cover += [head]
        for k in keys:
            m = full[k] or {}
            def _num(v):
                return v if isinstance(v, (int, float)) else float("nan")
            cover += [f"  {k:10s} {_num(m.get('seg_snr_db')):8.2f} "
                      f"{_num(m.get('si_sdr_db')):8.2f} "
                      f"{m.get('stoi', '?')}"]
    else:
        cover += ["", "levels dBFS (no clean reference):"]
        for k, v in metrics.get("level_db", {}).items():
            cover += [f"  {k:10s} {v:.2f}"]

    with PdfPages(out) as pdf:
        pdf.savefig(text_page("Drone Audio Session Report", cover))
        for png in pngs:
            img = matplotlib.image.imread(os.path.join(session_dir, png))
            fig = Figure(figsize=(8.27, 11.69 * 0.45))
            ax = fig.subplots(1, 1)
            ax.imshow(img)
            ax.axis("off")
            ax.set_title(png, fontsize=10, loc="left")
            fig.tight_layout()
            pdf.savefig(fig)
    return out
