"""Classical DSP front-end: pre-emphasis -> VAD-gated time-domain NLMS ->
notch bank -> adaptive spectral-subtraction OR Wiener post-filter ->
HF restore + compression.

Proven 2-mic adaptive-cancellation design (see git history for the
original research scripts); refactored for the desktop app with no
plotting and no file IO inside the core (wav helpers included for the
app layer).

Dependencies: numpy + scipy only (+pystoi optionally for STOI).
"""

import numpy as np
from scipy import signal as scipy_signal

FS = 16000

# ---------------------------------------------------------------------------
# wav IO (soundfile if present, else scipy.io.wavfile stdlib wave fallback)


def load_wav(path, target_fs=FS):
    try:
        import soundfile as sf
        audio, fs = sf.read(path, dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
    except ImportError:
        from scipy.io import wavfile
        fs, data = wavfile.read(path)
        if data.ndim > 1:
            data = data.mean(axis=1)
        if np.issubdtype(data.dtype, np.integer):
            audio = data.astype(np.float32) / float(
                np.iinfo(data.dtype).max)
        else:
            audio = data.astype(np.float32)
        fs = int(fs)
    audio = np.asarray(audio, dtype=np.float64)
    if fs != target_fs:
        n = int(len(audio) * target_fs / fs)
        audio = scipy_signal.resample(audio, n).astype(np.float64)
    peak = np.max(np.abs(audio)) + 1e-9
    if peak > 1.0:
        audio = audio / peak
    return audio, target_fs


def load_wav_channels(path, target_fs=FS):
    """Load a WAV keeping channels. Returns (list_of_1d_float64, fs).
    Stereo drone captures are ch0 = MAIN mic, ch1 = REF mic."""
    from scipy.io import wavfile
    fs, data = wavfile.read(path)
    fs = int(fs)
    if data.ndim == 1:
        data = data[:, None]
    if np.issubdtype(data.dtype, np.integer):
        data = data.astype(np.float64) / float(np.iinfo(data.dtype).max + 1)
    else:
        data = data.astype(np.float64)
    chans = []
    for c in range(data.shape[1]):
        x = data[:, c]
        if fs != target_fs:
            x = scipy_signal.resample(x, int(len(x) * target_fs / fs))
        peak = np.max(np.abs(x)) + 1e-9
        chans.append(x / peak if peak > 1.0 else x)
    return chans, target_fs


def save_wav(path, audio, fs=FS):
    audio = np.asarray(audio, dtype=np.float64)
    audio = np.clip(audio, -1.0, 1.0)
    try:
        import soundfile as sf
        sf.write(path, audio.astype(np.float32), fs)
    except ImportError:
        from scipy.io import wavfile
        wavfile.write(path, fs, (audio * 32767.0).astype(np.int16))

# ---------------------------------------------------------------------------
# pre / de-emphasis


def pre_emphasis(audio, coeff=0.97):
    out = np.empty_like(audio)
    out[0] = audio[0]
    out[1:] = audio[1:] - coeff * audio[:-1]
    return out


def de_emphasis(audio, coeff=0.97):
    x = np.nan_to_num(np.asarray(audio, dtype=np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)
    if x.size == 0:
        return x
    # lfilter(b=[1], a=[1,-coeff]) is the exact vectorised form.
    return scipy_signal.lfilter([1.0], [1.0, -float(coeff)], x)

# ---------------------------------------------------------------------------
# VAD


def highpass_for_vad(audio, fs=FS, cutoff=300.0):
    sos = scipy_signal.butter(4, cutoff / (fs / 2.0), btype="high",
                              output="sos")
    return scipy_signal.sosfilt(sos, audio)


def compute_vad_mask(audio, fs=FS, frame_ms=20.0, energy_threshold=0.02,
                     zcr_threshold=0.15, hangover_frames=8):
    frame_len = max(1, int(fs * frame_ms / 1000.0))
    mask = np.zeros(len(audio), dtype=bool)
    hangover = 0
    for i in range(0, len(audio) - frame_len, frame_len):
        frame = audio[i:i + frame_len]
        energy = float(np.mean(frame ** 2))
        zcr = float(np.mean(np.abs(np.diff(np.sign(frame))))) / 2.0
        active = (energy > energy_threshold) or (
            energy > energy_threshold * 0.5 and zcr > zcr_threshold)
        if active:
            hangover = hangover_frames
        elif hangover > 0:
            hangover -= 1
        mask[i:i + frame_len] = hangover > 0
    return mask


def adaptive_vad_threshold(d_hp, fs=FS, warmup_s=8.0, factor=3.0,
                           floor=1e-4):
    n = min(len(d_hp), int(warmup_s * fs))
    e = float(np.mean(d_hp[:max(n, 1)] ** 2))
    return max(e * factor, floor)

# ---------------------------------------------------------------------------
# NLMS adaptive filter (VAD-gated, circular buffer)


def nlms_filter(d, x, vad_mask, filter_length=256, mu=0.05, delta=1e-6,
                progress_cb=None, fs=FS):
    d = np.nan_to_num(np.asarray(d, dtype=np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)
    x = np.nan_to_num(np.asarray(x, dtype=np.float64),
                      nan=0.0, posinf=0.0, neginf=0.0)
    n_min = min(len(d), len(x))
    d, x = d[:n_min], x[:n_min]
    if n_min == 0:
        raise ValueError("nlms_filter: empty input signal")
    L = max(1, int(filter_length))
    N = len(d)
    w = np.zeros(L)
    x_buf = np.zeros(L)
    buf_idx = 0
    e = np.zeros(N)
    offsets = np.arange(L)
    report_every = max(1, fs * 2)
    for n in range(N):
        x_buf[buf_idx] = x[n]
        x_frame = x_buf[(buf_idx - offsets) % L]
        y_hat = float(np.dot(w, x_frame))
        e[n] = d[n] - y_hat
        gated = bool(vad_mask[n]) if n < len(vad_mask) else False
        if not gated:
            norm = delta + float(np.dot(x_frame, x_frame))
            w += (mu * e[n] * x_frame) / norm
        buf_idx = (buf_idx + 1) % L
        if progress_cb is not None and (n % report_every == 0):
            progress_cb(n / N)
    if progress_cb is not None:
        progress_cb(1.0)
    return e, w

# ---------------------------------------------------------------------------
# notch bank


def notch_filter(audio, fs, freq, q):
    from scipy.signal import iirnotch, sosfilt, tf2sos
    b, a = iirnotch(freq / (fs / 2.0), q)
    return sosfilt(tf2sos(b, a), audio)


def apply_notch_filters(audio, fs=FS, freqs=(1450, 1550, 3000),
                        qs=(30, 30, 40)):
    out = np.nan_to_num(np.asarray(audio, dtype=np.float64),
                        nan=0.0, posinf=0.0, neginf=0.0)
    applied = []
    for f, q in zip(freqs or (), qs or ()):
        try:
            f, q = float(f), float(q)
        except (TypeError, ValueError):
            continue
        if not (0 < f < fs / 2) or not (q > 0):
            applied.append(f"skip {f}Hz")
            continue
        out = notch_filter(out, fs, f, q)
        applied.append(f"{f:g}Hz Q={q:g}")
    if not applied:
        applied.append("none")
    return out, applied

# ---------------------------------------------------------------------------
# post-filters


def _stft_mag_phase(audio, fs, frame_len=512, hop=256):
    f, t, Z = scipy_signal.stft(audio, fs=fs, nperseg=frame_len,
                                noverlap=frame_len - hop)
    return f, t, Z, np.abs(Z), np.angle(Z)


def spectral_subtraction_adaptive(audio, fs=FS, noise_start=4.0,
                                  noise_dur=1.0, beta=0.05):
    frame_len, hop = 512, 256
    f, t, Z, mag, phase = _stft_mag_phase(audio, fs, frame_len, hop)
    s0 = int(noise_start * fs / hop)
    s1 = s0 + int(noise_dur * fs / hop)
    s0 = min(max(s0, 0), mag.shape[1] - 1)
    s1 = min(max(s1, s0 + 1), mag.shape[1])
    noise_mag = np.mean(mag[:, s0:s1], axis=1, keepdims=True)
    freqs = np.linspace(0, fs / 2.0, mag.shape[0])
    alpha = np.ones(len(freqs))
    alpha[freqs < 300] = 0.5
    alpha[(freqs >= 300) & (freqs < 1000)] = 1.0
    alpha[(freqs >= 1000) & (freqs < 3500)] = 1.5
    alpha[freqs >= 3500] = 1.2
    alpha = alpha[:, None]
    clean_mag = np.maximum(mag - alpha * noise_mag, beta * noise_mag)
    _, rec = scipy_signal.istft(clean_mag * np.exp(1j * phase), fs=fs,
                                nperseg=frame_len,
                                noverlap=frame_len - hop)
    return np.asarray(rec[:len(audio)])


def wiener_postfilter(audio, fs=FS, noise_start=4.0, noise_dur=2.0,
                      alpha_gain=0.85, gain_floor=0.15):
    frame_len, hop = 512, 256
    _, _, Z = scipy_signal.stft(audio, fs=fs, nperseg=frame_len,
                                noverlap=frame_len - hop)
    power = np.abs(Z) ** 2
    n0 = int(noise_start * fs / hop)
    n1 = min(n0 + int(noise_dur * fs / hop), power.shape[1])
    n0 = min(max(n0, 0), power.shape[1] - 1)
    n1 = max(n1, n0 + 1)
    noise_est = np.maximum(np.mean(power[:, n0:n1], axis=1, keepdims=True),
                           1e-12)
    snr_est = np.maximum(power / noise_est - 1.0, 0.0)
    gain_inst = np.maximum(snr_est / (snr_est + 1.0), gain_floor)
    gain = np.zeros_like(gain_inst)
    gain[:, 0] = gain_inst[:, 0]
    for l in range(1, gain.shape[1]):
        gain[:, l] = (alpha_gain * gain[:, l - 1]
                      + (1.0 - alpha_gain) * gain_inst[:, l])
    _, rec = scipy_signal.istft(gain * Z, fs=fs, nperseg=frame_len,
                                noverlap=frame_len - hop)
    return np.asarray(rec[:len(audio)])


def hf_restore(audio, fs=FS, cutoff=3000.0, gain_db=3.0):
    from scipy.signal import butter, sosfilt
    sos = butter(2, cutoff / (fs / 2.0), btype="high", output="sos")
    hf = sosfilt(sos, audio)
    return audio + (10.0 ** (gain_db / 20.0) - 1.0) * hf


def compress(audio, threshold=0.3, ratio=4.0, makeup_gain=1.2):
    out = np.array(audio, dtype=np.float64, copy=True)
    m = np.abs(out) > threshold
    out[m] = np.sign(out[m]) * (threshold + (np.abs(out[m]) - threshold)
                                / ratio)
    return out * makeup_gain

# ---------------------------------------------------------------------------
# metrics


def segmental_snr(clean, processed, fs=FS, frame_ms=20.0):
    fl = max(1, int(fs * frame_ms / 1000.0))
    vals = []
    for i in range(0, len(clean) - fl, fl):
        c, p = clean[i:i + fl], processed[i:i + fl]
        sp = float(np.mean(c ** 2))
        if sp < 1e-6:
            continue
        vals.append(float(np.clip(10.0 * np.log10(
            sp / (float(np.mean((p - c) ** 2)) + 1e-12)), -10, 35)))
    return float(np.mean(vals)) if vals else 0.0


def compute_metrics(clean, processed, fs=FS):
    n = min(len(clean), len(processed))
    if n == 0:
        return {"snr_db": 0.0, "seg_snr_db": 0.0, "si_sdr_db": 0.0,
                "stoi": None}
    clean = np.nan_to_num(np.asarray(clean[:n], dtype=np.float64),
                          nan=0.0, posinf=0.0, neginf=0.0)
    proc = np.nan_to_num(np.asarray(processed[:n], dtype=np.float64),
                         nan=0.0, posinf=0.0, neginf=0.0)
    out = {}
    sig_pwr = float(np.mean(clean ** 2))
    noise_pwr = float(np.mean((proc - clean) ** 2))
    out["snr_db"] = float(10.0 * np.log10((sig_pwr + 1e-12)
                                          / (noise_pwr + 1e-12)))
    out["seg_snr_db"] = segmental_snr(clean, proc, fs)
    alpha = float(np.dot(proc, clean) / (float(np.dot(clean, clean))
                                         + 1e-12))
    proj = alpha * clean
    out["si_sdr_db"] = float(10.0 * np.log10(
        (float(np.mean(proj ** 2)) + 1e-12) / (float(np.mean((proc - proj) ** 2))
                                     + 1e-12)))
    try:
        from pystoi import stoi
        out["stoi"] = float(stoi(clean, proc, fs, extended=False))
    except Exception:
        out["stoi"] = None
    return out

# ---------------------------------------------------------------------------
# full pipeline


def simulate_two_mics(speech, drone_noise, speech_gain=0.6,
                      noise_gain_main=0.8, noise_gain_ref=0.9,
                      ref_delay_ms=0.5, speech_leakage=0.05, fs=FS, seed=42):
    delay = int(ref_delay_ms * fs / 1000.0)
    d = speech_gain * speech + noise_gain_main * drone_noise
    dd = np.roll(drone_noise, delay)
    dd[:delay] = 0.0
    x = noise_gain_ref * dd + speech_leakage * speech
    rng = np.random.default_rng(seed=seed)
    d = d + 0.005 * rng.standard_normal(len(d))
    x = x + 0.005 * rng.standard_normal(len(x))
    d = d / (np.max(np.abs(d)) + 1e-9)
    x = x / (np.max(np.abs(x)) + 1e-9)
    return d, x


def run_full_pipeline(main, ref=None, fs=FS, use_nlms=True,
                      filter_length=256, mu=0.05,
                      notch_freqs=(1450, 1550, 3000),
                      notch_qs=(30, 30, 40),
                      postfilter="specsub",  # "specsub" | "wiener"
                      pre_emphasis_coeff=0.97, hf_gain_db=3.0,
                      noise_start=4.0, vad_factor=3.0, input_gain_db=0.0,
                      progress_cb=None):
    """Run notch + NLMS + post-filter chain.

    main : main-mic signal (speech + drone noise)
    ref  : reference-mic signal (noise only) or None for single-mic live feed
    input_gain_db : post-capture digital gain applied EQUALLY to main and
                    ref (preserves mic balance for NLMS). If the boosted
                    peak would exceed full scale it is peak-limited to 0.99
                    and a note is recorded - a boost can never clip.
    Returns dict with every stage waveform + vad mask + flags.
    """
    main = np.asarray(main, dtype=np.float64)
    stages = {"noisy": main}
    notes = []

    # -- input gain (user boost for quiet feeds) ---------------------------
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
            notes.append(f"Input gain {input_gain_db:+.1f} dB peak-limited "
                         f"to 0.99 (no clipping)")
        else:
            notes.append(f"Input gain {input_gain_db:+.1f} dB applied")
    stages["noisy"] = main

    def prog(frac, label):
        if progress_cb is not None:
            progress_cb(label, frac)

    # -- VAD on pre-cancelled / highpassed main ---------------------------
    if ref is not None:
        x_scaled = ref * 0.9
        d_for_vad = main - x_scaled
        notes.append("VAD input: main minus scaled reference (pre-cancel)")
    else:
        d_for_vad = main
        notes.append("VAD input: main mic (single-mic mode)")
    d_hp = highpass_for_vad(d_for_vad, fs)
    thr = adaptive_vad_threshold(d_hp, fs, factor=vad_factor)
    vad = compute_vad_mask(d_hp, fs, energy_threshold=thr)
    notes.append(f"Adaptive VAD threshold {thr:.5f}, "
                 f"speech {100.0 * np.mean(vad):.1f}%")

    # -- NLMS (needs reference mic) ----------------------------------------
    cur = main
    nlms_on = bool(use_nlms and ref is not None)
    if nlms_on:
        prog(0.0, "NLMS")
        d_e = pre_emphasis(cur, pre_emphasis_coeff)
        x_e = pre_emphasis(np.asarray(ref, dtype=np.float64),
                           pre_emphasis_coeff)
        e, _ = nlms_filter(d_e, x_e, vad, filter_length=filter_length,
                           mu=mu, fs=fs,
                           progress_cb=lambda f: prog(f, "NLMS"))
        cur = de_emphasis(e, pre_emphasis_coeff)
        stages["nlms"] = cur
        notes.append(f"NLMS {filter_length}-tap mu={mu} (VAD-gated)")
    else:
        stages["nlms"] = cur
        notes.append("NLMS skipped (no reference mic)" if ref is None
                     else "NLMS disabled by user")

    # -- notch bank ----------------------------------------------------------
    prog(0.0, "Notch")
    cur, applied = apply_notch_filters(cur, fs, notch_freqs, notch_qs)
    stages["notched"] = cur
    notes.append("Notch: " + ", ".join(applied))
    prog(1.0, "Notch")

    # -- post-filter ---------------------------------------------------------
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
        notes.append("Adaptive spec-sub + HF restore "
                     f"(+{hf_gain_db}dB) + 4:1 compression")
    stages["dsp_out"] = post
    prog(1.0, "Post-filter")

    peak = np.max(np.abs(post)) + 1e-9
    if peak > 0.99:
        stages["dsp_out"] = post * (0.99 / peak)

    return {"stages": stages, "vad_mask": vad, "notes": notes,
            "nlms_active": nlms_on, "fs": fs}
