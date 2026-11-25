"""Advanced DSP front-end: frequency-domain block NLMS (overlap-save,
constrained) + double-talk detection + variable step size + wind/DC
handling. A faster, longer, more principled alternative to the sample-loop
time-domain NLMS in dsp_pipeline.py (which is left untouched).

Dependencies: numpy + scipy only.
"""

import numpy as np
from scipy import signal as scipy_signal

FS = 16000

# ---------------------------------------------------------------------------
# DC + low-frequency (wind) conditioning — always safe, applied to inputs


def _sanitize(audio):
    """Coerce to finite float64; non-finite samples become 0."""
    x = np.asarray(audio, dtype=np.float64)
    if x.size == 0:
        return x
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)


def dc_blocker(audio):
    """First-order DC blocker: y = x - x[-1] + 0.995*y[-1]."""
    x = _sanitize(audio)
    if x.size == 0:
        return x
    # lfilter(b=[1,-1], a=[1,-0.995]) is the exact vectorised form.
    return scipy_signal.lfilter([1.0, -1.0], [1.0, -0.995], x)


def lowcut(audio, fs=FS, cutoff=60.0):
    """Gentle high-pass that removes DC/wind rumble but keeps speech and
    the drone harmonics the canceller needs (all are well above 60 Hz)."""
    sos = scipy_signal.butter(4, cutoff / (fs / 2.0), btype="high",
                              output="sos")
    return scipy_signal.sosfilt(sos, np.asarray(audio, dtype=np.float64))


def condition_inputs(main, ref, fs=FS):
    main = lowcut(dc_blocker(main), fs)
    if ref is not None:
        ref = lowcut(dc_blocker(ref), fs)
        n = min(len(main), len(ref))
        main, ref = main[:n], ref[:n]
    return main, ref

# ---------------------------------------------------------------------------
# double-talk detectors — return per-BLOCK boolean mask (True = speech /
# double-talk present -> FREEZE adaptation for that block)


def _apply_hangover(mask, hang):
    if hang <= 0:
        return mask
    out = np.array(mask, dtype=bool, copy=True)
    run = 0
    for i in range(len(out)):
        if out[i]:
            run = hang
        elif run > 0:
            out[i] = True
            run -= 1
    return out


def dtd_geigel(d, x, taps=1024, block=256, thresh=2.0, hangover=5):
    """Geigel detector, block version, with SELF-CALIBRATING path gain.

    Classic Geigel assumes the echo in main is weaker than the reference,
    which fails when both mics are peak-normalised independently (or the
    acoustic path amplifies). Instead we track G = the FLOOR of the
    main/ref peak ratio (noise-only level; speech can only push the ratio
    UP, so floor-tracking locks onto the drone path and ignores speech),
    and freeze when the current ratio exceeds `thresh` x G (thresh ~2.0 =
    +6 dB, the classic Geigel margin). A slow upward leak lets G follow
    genuine path changes; sudden changes safely freeze until it catches
    up. No tuned absolute threshold, no warm-up assumption.
    Returns (mask, G_final)."""
    d = np.asarray(d, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    n_blocks = int(np.ceil(len(d) / block))
    mask = np.zeros(n_blocks, dtype=bool)
    ax = np.abs(x)
    G = 1.0
    for k in range(n_blocks):
        s, e = k * block, min((k + 1) * block, len(d))
        peak_d = float(np.max(np.abs(d[s:e]))) if e > s else 0.0
        w0 = max(0, s - taps)
        peak_x = float(np.max(ax[w0:e])) if e > w0 else 0.0
        ratio = peak_d / (peak_x + 1e-12)
        mask[k] = ratio >= thresh * G
        G = min(ratio, G * 1.002 + 1e-9)
    return _apply_hangover(mask, hangover), G


def dtd_coherence(d, x, fs=FS, block=256, n_fft=512, thresh=0.8,
                  hangover=3):
    """Magnitude-squared-coherence detector. Drone noise is strongly
    correlated between mics (MSC near 1); near-end speech is uncorrelated
    with the reference and collapses the coherence. Freeze blocks whose
    mean MSC falls BELOW thresh. Spectra are averaged across blocks
    (single-block coherence is identically 1 and meaningless); the mean
    is energy-weighted so     dead bins cannot drag it down. Loud-but-
    correlated rotor bursts keep adapting — the principled advantage
    over energy gating. The freeze threshold is RELATIVE: Cmax tracks the
    recent best (noise-only) coherence and blocks freeze when coherence
    drops below `thresh` x Cmax, so no absolute level tuning is needed."""
    d = np.asarray(d, dtype=np.float64)
    x = np.asarray(x, dtype=np.float64)
    n_blocks = int(np.ceil(len(d) / block))
    mask = np.zeros(n_blocks, dtype=bool)
    Pdx = np.zeros(n_fft // 2 + 1, dtype=complex)
    Pdd = np.zeros(n_fft // 2 + 1)
    Pxx = np.zeros(n_fft // 2 + 1)
    alpha = 0.7
    Cmax = 0.5
    win = np.hanning(min(block, n_fft))
    for k in range(n_blocks):
        s, e = k * block, min((k + 1) * block, len(d))
        db = d[s:e] * win[:e - s]
        xb = x[s:e] * win[:e - s]
        Df = np.fft.rfft(db, n_fft)
        Xf = np.fft.rfft(xb, n_fft)
        inst_dx = Df * np.conj(Xf)
        inst_dd = np.abs(Df) ** 2
        inst_xx = np.abs(Xf) ** 2
        if k == 0:
            Pdx, Pdd, Pxx = inst_dx, inst_dd, inst_xx
        else:
            Pdx = alpha * Pdx + (1 - alpha) * inst_dx
            Pdd = alpha * Pdd + (1 - alpha) * inst_dd
            Pxx = alpha * Pxx + (1 - alpha) * inst_xx
        msc_bins = (np.abs(Pdx) ** 2) / (Pdd * Pxx + 1e-12)
        w = Pdd / (np.mean(Pdd) + 1e-12)
        msc = float(np.sum(w * msc_bins) / (np.sum(w) + 1e-12))
        Cmax = max(msc, Cmax * 0.9995)
        mask[k] = msc < thresh * Cmax
    return _apply_hangover(mask, hangover)

# ---------------------------------------------------------------------------
# wind-gust detector — freezes on gusts (sub-band energy ratio)


def wind_gust_mask(audio, fs=FS, cutoff=250.0, win_s=0.5,
                   ratio_thresh=0.93, hangover=2):
    """True when low-band (<cutoff) energy dominates the frame — the
    signature of a wind gust (or handling thump). Steady rotor wash sits
    well below this ratio; gusts spike above it."""
    x = np.asarray(audio, dtype=np.float64)
    sos = scipy_signal.butter(4, cutoff / (fs / 2.0), btype="low",
                              output="sos")
    low = scipy_signal.sosfilt(sos, x)
    fl = max(1, int(win_s * fs))
    n = int(np.ceil(len(x) / fl))
    mask = np.zeros(n, dtype=bool)
    for k in range(n):
        s, e = k * fl, min((k + 1) * fl, len(x))
        tot = float(np.mean(x[s:e] ** 2)) + 1e-12
        lo = float(np.mean(low[s:e] ** 2))
        mask[k] = (lo / tot) > ratio_thresh
    return _apply_hangover(mask, hangover), fl

# ---------------------------------------------------------------------------
# frequency-domain block NLMS (constrained overlap-save) + variable step size


def fblms(d, x, freeze_blocks=None, taps=1024, block=256, mu_min=0.01,
          mu_max=0.3, vss=True, delta=None, lam=0.9, progress_cb=None):
    """Constrained FBLMS with per-bin power normalisation and a variable
    step size: mu starts near mu_max when the error is large (fast
    convergence / rotor tracking) and relaxes toward mu_min as the
    residual approaches its floor (stability + low misadjustment).

    delta : regularisation floor; None = adaptive per block
            (2% of mean bin power), which keeps near-silent bins from
            amplifying gradient noise on tonal inputs.
    freeze_blocks : per-block bool array (True = skip weight update).
    Returns (error_signal, final_weights_time, mu_per_block).
    """
    d = _sanitize(d)
    x = _sanitize(x)
    if d.size == 0 or x.size == 0:
        raise ValueError("fblms: empty input signal")
    n = min(len(d), len(x))
    d, x = d[:n], x[:n]
    orig_len = len(d)
    M, L = max(1, int(taps)), max(1, int(block))
    N = M + L
    n_blocks = int(np.ceil(len(d) / L))
    pad = n_blocks * L - len(d)
    if pad:
        d = np.concatenate([d, np.zeros(pad)])
    # x needs M-1 history before sample 0, and the last block's N-point
    # window must stay in range: total = (n_blocks-1)*L + N = n_blocks*L+M
    need = n_blocks * L + M
    x_ext = np.concatenate([np.zeros(M - 1), x])
    if len(x_ext) < need:
        x_ext = np.concatenate([x_ext, np.zeros(need - len(x_ext))])
    W = np.zeros(N, dtype=complex)
    P = np.full(N, 1e-3)
    e_out = np.zeros(n_blocks * L)
    mu_trace = np.zeros(n_blocks)
    Pe, Pn = 1e-3, 1e-3
    ema = 0.9
    for k in range(n_blocks):
        s = k * L
        Xk = np.fft.fft(x_ext[s:s + N])
        Yk = Xk * W
        yk = np.fft.ifft(Yk).real
        yb = yk[M:M + L]
        eb = d[s:s + L] - yb
        e_out[s:s + L] = eb
        # variable step size from residual statistics
        inst = float(np.mean(eb ** 2)) + 1e-12
        Pe = ema * Pe + (1 - ema) * inst
        Pn = min(Pe, Pn * 1.001 + 1e-15)
        frac = max(0.0, 1.0 - Pn / (Pe + 1e-15))
        mu_k = (mu_min + (mu_max - mu_min) * frac) if vss else mu_max
        mu_trace[k] = mu_k
        frozen = (freeze_blocks is not None and k < len(freeze_blocks)
                  and bool(freeze_blocks[k]))
        if not frozen:
            Ek = np.fft.fft(np.concatenate([np.zeros(M), eb]))
            if k == 0:
                P = np.abs(Xk) ** 2 + (delta if delta is not None else 0.0)
            else:
                P = lam * P + (1 - lam) * (np.abs(Xk) ** 2)
            dk = delta if delta is not None else 0.02 * float(np.mean(P))
            G = np.conj(Xk) * Ek / (P + dk)
            g = np.fft.ifft(G)
            g[M:] = 0.0                      # gradient constraint
            W = W + mu_k * np.fft.fft(g)
        if progress_cb is not None and (k % 50 == 0 or k == n_blocks - 1):
            progress_cb(k / n_blocks)
    if progress_cb is not None:
        progress_cb(1.0)
    w_time = np.fft.ifft(W).real[:M]
    return e_out[:orig_len], w_time, mu_trace


def _expand_block_mask(mask, block, n):
    if mask is None:
        return np.zeros(n, dtype=bool)
    out = np.zeros(n, dtype=bool)
    for k, v in enumerate(mask):
        if v:
            out[k * block:min((k + 1) * block, n)] = True
    return out

# ---------------------------------------------------------------------------
# full advanced pipeline (same stages-dict contract as the classic one)


def run_advanced_pipeline(main, ref=None, fs=FS, use_nlms=True,
                          taps=1024, block=256, mu_min=0.01, mu_max=0.3,
                          vss=True, delta=None, dtd="geigel", dtd_thresh=None,
                          wind_freeze=True, wind_ratio=0.93,
                          notch_freqs=(1450, 1550, 3000),
                          notch_qs=(30, 30, 40),
                          postfilter="specsub", pre_emphasis_coeff=0.97,
                          hf_gain_db=3.0, noise_start=4.0,
                          input_gain_db=0.0, progress_cb=None):
    """Advanced chain: input gain -> DC/wind conditioning -> DTD-gated
    FBLMS (1024 taps default) -> notch -> post-filter -> HF+compress.

    dtd : "geigel" | "coherence" | "off" (off = always adapt).
    Returns dict like dsp_pipeline.run_full_pipeline plus dt_mask
    (per-sample freeze mask), gust_mask, mu_trace and extra notes.
    """
    from dsp_pipeline import (pre_emphasis, de_emphasis, apply_notch_filters,
                              spectral_subtraction_adaptive, wiener_postfilter,
                              hf_restore, compress)
    main = _sanitize(main)
    if ref is not None:
        ref = _sanitize(ref)
        n = min(len(main), len(ref))
        main, ref = main[:n], ref[:n]
    if main.size == 0:
        raise ValueError("run_advanced_pipeline: empty main signal")
    taps, block = max(64, int(taps)), max(1, int(block))
    stages = {}
    notes = []

    def prog(frac, label):
        if progress_cb is not None:
            progress_cb(label, frac)

    # -- input gain (same contract as classic) --------------------------------
    if input_gain_db:
        g = 10.0 ** (float(input_gain_db) / 20.0)
        main = main * g
        if ref is not None:
            ref = np.asarray(ref, dtype=np.float64) * g
        peak = max(float(np.max(np.abs(main))),
                   float(np.max(np.abs(ref))) if ref is not None else 0.0)
        if peak > 1.0:
            main = main * (0.99 / peak)
            if ref is not None:
                ref = ref * (0.99 / peak)
            notes.append(f"Input gain {input_gain_db:+.1f} dB peak-limited")
        else:
            notes.append(f"Input gain {input_gain_db:+.1f} dB applied")
    stages["noisy"] = main

    # -- conditioning -----------------------------------------------------------
    main_c, ref_c = condition_inputs(main, ref, fs)
    notes.append("DC blocker + 60 Hz low-cut on inputs (wind/DC handling)")

    # -- double-talk detection ----------------------------------------------------
    n_blocks = int(np.ceil(len(main_c) / block))
    dt_blocks = np.zeros(n_blocks, dtype=bool)
    if ref_c is not None and use_nlms and dtd != "off":
        prog(0.0, "DTD")
        if dtd == "coherence":
            th = 0.8 if dtd_thresh is None else dtd_thresh
            dt_blocks = dtd_coherence(main_c, ref_c, fs, block, thresh=th)
            notes.append(f"Coherence DTD (thr={th}): "
                         f"{100*np.mean(dt_blocks):.1f}% blocks frozen")
        else:
            th = 2.0 if dtd_thresh is None else dtd_thresh
            dt_blocks, Gcal = dtd_geigel(main_c, ref_c, taps, block,
                                         thresh=th)
            notes.append(f"Geigel DTD (margin={th}x, path gain~{Gcal:.2f}): "
                         f"{100*np.mean(dt_blocks):.1f}% blocks frozen")
        prog(1.0, "DTD")

    # -- wind gusts also freeze -----------------------------------------------------
    gust_blocks = np.zeros(n_blocks, dtype=bool)
    if wind_freeze:
        try:
            gm, fl = wind_gust_mask(main_c, fs, ratio_thresh=wind_ratio)
            for k, v in enumerate(gm):
                if v:
                    s0, s1 = (k * fl) // block, ((k + 1) * fl) // block
                    gust_blocks[s0:min(s1 + 1, n_blocks)] = True
            if np.any(gust_blocks):
                notes.append(f"Wind-gust freeze on "
                             f"{100*np.mean(gust_blocks):.1f}% blocks")
        except Exception:
            notes.append("Wind-gust detector skipped (short/invalid input)")
    if len(dt_blocks) != n_blocks:
        dt_blocks = np.zeros(n_blocks, dtype=bool)
    if len(gust_blocks) != n_blocks:
        gust_blocks = np.zeros(n_blocks, dtype=bool)
    freeze = dt_blocks | gust_blocks
    dt_mask = _expand_block_mask(dt_blocks, block, len(main_c))
    gust_mask = _expand_block_mask(gust_blocks, block, len(main_c))

    # -- FBLMS -----------------------------------------------------------------------
    cur = main_c
    nlms_on = bool(use_nlms and ref_c is not None)
    if nlms_on:
        prog(0.0, "FBLMS")
        d_e = pre_emphasis(cur, pre_emphasis_coeff)
        x_e = pre_emphasis(ref_c, pre_emphasis_coeff)
        e, _, mu_trace = fblms(d_e, x_e, freeze, taps=taps, block=block,
                               mu_min=mu_min, mu_max=mu_max, vss=vss,
                               delta=delta,
                               progress_cb=lambda f: prog(f, "FBLMS"))
        cur = de_emphasis(e, pre_emphasis_coeff)
        stages["nlms"] = cur
        vss_txt = f"VSS {mu_min}-{mu_max}" if vss else f"fixed mu={mu_max}"
        notes.append(f"FBLMS {taps}-tap/{block}-block, {vss_txt} "
                     f"(mu start {mu_trace[0]:.3f} -> end {mu_trace[-1]:.3f})")
    else:
        stages["nlms"] = cur
        mu_trace = np.zeros(n_blocks)
        notes.append("FBLMS skipped (no reference mic)" if ref_c is None
                     else "FBLMS disabled by user")

    # -- notch + post-filter (shared with classic) --------------------------------------
    prog(0.0, "Notch")
    cur, applied = apply_notch_filters(cur, fs, notch_freqs, notch_qs)
    stages["notched"] = cur
    notes.append("Notch: " + ", ".join(applied))
    prog(1.0, "Notch")

    prog(0.0, "Post-filter")
    ns = min(noise_start, max(0.5, (len(cur) / fs) * 0.25))
    if postfilter == "wiener":
        post = wiener_postfilter(cur, fs, noise_start=ns,
                                 noise_dur=min(2.0, len(cur) / fs - ns))
        notes.append("Wiener post-filter (smoothed gain, floor -16dB)")
    else:
        post = spectral_subtraction_adaptive(cur, fs, noise_start=ns)
        post = hf_restore(post, fs, gain_db=hf_gain_db)
        post = compress(post)
        notes.append(f"Adaptive spec-sub + HF restore (+{hf_gain_db}dB) "
                     f"+ 4:1 compression")
    stages["dsp_out"] = post
    prog(1.0, "Post-filter")

    peak = np.max(np.abs(post)) + 1e-9
    if peak > 0.99:
        stages["dsp_out"] = post * (0.99 / peak)

    return {"stages": stages, "dt_mask": dt_mask, "gust_mask": gust_mask,
            "mu_trace": mu_trace, "notes": notes,
            "nlms_active": nlms_on, "fs": fs}
