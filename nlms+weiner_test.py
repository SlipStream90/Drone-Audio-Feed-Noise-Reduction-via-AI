"""
=============================================================
Drone Audio Enhancement - Feasibility Study
2-Mic NLMS + Notch + Spectral Sub vs Wiener Comparison
=============================================================

FOLDER STRUCTURE:
    C:\drone_project\
        drone_noise.wav       <- quadcopter recording from freesound.org
        clean_speech.wav      <- your voice recording
        drone_audio_feasibility.py  <- this script

USAGE:
    cd C:\drone_project
    python drone_audio_feasibility.py

OUTPUTS:
    results\
        01_signals_time.png         <- time domain plots
        02_fft_comparison.png       <- FFT before vs after
        03_spectrogram_main.png     <- main mic spectrogram
        04_spectrogram_output.png   <- output spectrogram
        05_snr_summary.png          <- SNR improvement summary
        main_mic.wav                <- simulated main mic (noisy)
        reference_mic.wav           <- simulated reference mic
        nlms_output.wav             <- after NLMS
        nlms_notched.wav            <- after NLMS + notch filters
        final_spectral_sub.wav      <- after NLMS + notch + spectral subtraction
        final_wiener.wav            <- after NLMS + notch + Wiener post-filter
=============================================================
"""

import numpy as np
import scipy.signal as signal
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import soundfile as sf
import os
import sys
import warnings
from pystoi import stoi
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# CONFIGURATION — edit these if needed
# ─────────────────────────────────────────────
DNSMOS_AVAILABLE = False
CONFIG = {
    # Audio files
    "drone_noise_path": "drone_noise_1.wav",
    "clean_speech_path": "clean_speech_1.wav",

    # Target sample rate
    "fs": 16000,

    # Synthetic mic simulation
    "speech_gain": 0.6,           # how loud speech is in main mic
    "noise_gain_main": 0.8,       # motor noise level in main mic
    "noise_gain_ref": 0.9,        # motor noise level in reference mic (stronger)
    "ref_delay_ms": 0.5,          # acoustic delay between mics in milliseconds
    "speech_leakage": 0.05,       # how much speech leaks into reference mic (keep small)

    # NLMS parameters
    "filter_length": 256,         # number of filter taps
    "mu": 0.05,                   # step size — lower = stable but slow
    "delta": 1e-6,                # regularization — prevents divide by zero

    # VAD parameters
    "vad_frame_ms": 20,           # frame size in milliseconds
    "vad_energy_threshold": 0.02, # energy threshold for speech detection
    "vad_zcr_threshold": 0.15,    # zero-crossing rate threshold for fricatives
    "vad_hangover_frames": 8,     # keep VAD active N frames after speech ends

    # Notch filter parameters
    # Primary propeller harmonic at 1500 Hz — sits in F2 speech range, use narrow Q
    # Secondary harmonic at 3000 Hz — above most vowel formants, can use slightly wider Q
    "notch_freqs": [1500, 3000],  # Hz — propeller harmonics to remove
    "notch_qs":    [60,   40],    # Q factors — higher = narrower notch

    # Length matching
    "truncate_to_shortest": True,

    # Output
    "output_dir": "results",
}


# ─────────────────────────────────────────────
# UTILITY FUNCTIONS
# ─────────────────────────────────────────────

def print_header(text):
    print(f"\n{'='*55}")
    print(f"  {text}")
    print(f"{'='*55}")

def print_step(text):
    print(f"\n  ▶ {text}")

def print_ok(text):
    print(f"    ✓ {text}")

def print_warn(text):
    print(f"    ⚠ {text}")


def load_and_resample(path, target_fs):
    """Load audio file and resample to target sample rate."""
    audio, fs = sf.read(path)

    if audio.ndim > 1:
        audio = audio.mean(axis=1)
        print_ok(f"Converted stereo to mono: {path}")

    if fs != target_fs:
        num_samples = int(len(audio) * target_fs / fs)
        audio = signal.resample(audio, num_samples)
        print_ok(f"Resampled {fs}Hz → {target_fs}Hz: {path}")

    audio = audio / (np.max(np.abs(audio)) + 1e-9)
    return audio.astype(np.float64)


def trim_leading_silence(audio, fs, threshold=0.01, min_start_ms=100):
    """
    Trim leading silence from audio signal.
    Scans in frames and cuts from one frame before the first active frame.
    """
    frame_len = int(fs * min_start_ms / 1000)
    for i in range(0, len(audio) - frame_len, frame_len):
        if np.max(np.abs(audio[i:i + frame_len])) > threshold:
            trim_start = max(0, i - frame_len)
            print_ok(f"Trimmed {trim_start/fs:.2f}s of leading silence")
            return audio[trim_start:]
    return audio


def print_metrics_table(label, metrics):
    """Print a clean formatted metrics table."""
    print(f"\n  ── {label} ──")
    print(f"  {'Metric':<20} {'Value':>10}")
    print(f"  {'-'*32}")
    for k, v in metrics.items():
        if isinstance(v, float):
            print(f"  {k:<20} {v:>10.3f}")
        else:
            print(f"  {k:<20} {str(v):>10}")


def match_lengths(a, b, fs, labels=("Signal A", "Signal B")):
    """Match two signals to the same length by looping the shorter one."""
    len_a, len_b = len(a), len(b)

    if len_a == len_b:
        return a, b

    def loop_to_length(short, target_len, name):
        repeats = int(np.ceil(target_len / len(short)))
        looped  = np.tile(short, repeats)[:target_len]

        fade_len = min(int(0.01 * target_len), len(short) // 4, 256)
        fade_in  = np.linspace(0, 1, fade_len)
        fade_out = np.linspace(1, 0, fade_len)

        for i in range(1, repeats):
            boundary = i * len(short)
            if boundary + fade_len < target_len:
                looped[boundary - fade_len : boundary] *= fade_out
                looped[boundary : boundary + fade_len] *= fade_in

        print_ok(f"Looped {name} {repeats}x: {len(short)/fs:.1f}s → {target_len/fs:.1f}s")
        return looped

    if len_a < len_b:
        a = loop_to_length(a, len_b, labels[0])
    else:
        b = loop_to_length(b, len_a, labels[1])

    return a, b


def compute_segmental_snr(clean, processed, fs, frame_ms=20):
    """Segmental SNR — averaged over short frames, ignoring silent frames."""
    frame_len  = int(fs * frame_ms / 1000)
    snr_values = []

    for i in range(0, len(clean) - frame_len, frame_len):
        c = clean[i:i+frame_len]
        p = processed[i:i+frame_len]

        signal_power = np.mean(c**2)
        if signal_power < 1e-6:
            continue

        noise_power = np.mean((p - c)**2)
        snr = 10 * np.log10(signal_power / (noise_power + 1e-12))
        snr_values.append(np.clip(snr, -10, 35))

    return np.mean(snr_values) if snr_values else 0.0


# ─────────────────────────────────────────────
# METRICS
# ─────────────────────────────────────────────

def compute_all_metrics(clean, processed, fs):

    min_len   = min(len(clean), len(processed))
    clean     = clean[:min_len]
    processed = processed[:min_len]

    metrics = {}

    # 1. Global SNR
    noise        = processed - clean
    signal_power = np.mean(clean**2)
    noise_power  = np.mean(noise**2)
    metrics["SNR (dB)"] = 10 * np.log10(signal_power / (noise_power + 1e-12))

    # 2. Segmental SNR
    metrics["Seg-SNR (dB)"] = compute_segmental_snr(clean, processed, fs)

    # 3. SI-SDR
    alpha           = np.dot(processed, clean) / (np.dot(clean, clean) + 1e-12)
    projection      = alpha * clean
    noise_sisdr     = processed - projection
    metrics["SI-SDR (dB)"] = 10 * np.log10(
        np.mean(projection**2) / (np.mean(noise_sisdr**2) + 1e-12)
    )

    # 4. DNSMOS placeholder
    try:
        if DNSMOS_AVAILABLE:
            print("___")
        else:
            metrics["PESQ"] = "DNSMOS Not Installed"
    except Exception as ex:
        metrics["PESQ"] = f"N/A ({ex})"

    # 5. STOI
    try:
        metrics["STOI"] = stoi(clean, processed, fs, extended=False)
    except Exception as ex:
        metrics["STOI"] = f"N/A ({ex})"

    return metrics


# ─────────────────────────────────────────────
# STEP 1 — SIMULATE 2-MIC SETUP
# ─────────────────────────────────────────────

def simulate_two_mics(speech, drone_noise, cfg):
    """
    Simulate realistic 2-microphone drone recording scenario.

    Main mic (d):      speech + motor noise  (what drone camera mic hears)
    Reference mic (x): motor noise only      (what INMP441 on arm hears)
    """
    fs            = cfg["fs"]
    delay_samples = int(cfg["ref_delay_ms"] * fs / 1000)

    d = cfg["speech_gain"] * speech + cfg["noise_gain_main"] * drone_noise

    drone_delayed = np.roll(drone_noise, delay_samples)
    drone_delayed[:delay_samples] = 0
    x = cfg["noise_gain_ref"] * drone_delayed + cfg["speech_leakage"] * speech

    # Fixed seed for reproducible metrics
    rng = np.random.default_rng(seed=42)
    sensor_noise_level = 0.005
    d += sensor_noise_level * rng.standard_normal(len(d))
    x += sensor_noise_level * rng.standard_normal(len(x))

    d = d / (np.max(np.abs(d)) + 1e-9)
    x = x / (np.max(np.abs(x)) + 1e-9)

    return d, x


# ─────────────────────────────────────────────
# STEP 2 — VAD (energy + zero-crossing rate)
# ─────────────────────────────────────────────

def highpass_for_vad(audio, fs, cutoff=300):
    """High-pass filter to suppress drone fundamental before VAD."""
    from scipy.signal import butter, sosfilt
    sos = butter(4, cutoff / (fs / 2), btype='high', output='sos')
    return sosfilt(sos, audio)


def compute_vad_mask(signal_audio, fs, cfg):
    """
    Voice Activity Detection using energy + zero-crossing rate.
    ZCR catches fricatives (s, f, sh) that energy alone misses.
    Returns boolean array: True = speech present, False = noise only.
    """
    frame_len  = int(fs * cfg["vad_frame_ms"] / 1000)
    threshold  = cfg["vad_energy_threshold"]
    zcr_thresh = cfg.get("vad_zcr_threshold", 0.15)
    hangover   = cfg["vad_hangover_frames"]

    vad_mask         = np.zeros(len(signal_audio), dtype=bool)
    hangover_counter = 0

    for i in range(0, len(signal_audio) - frame_len, frame_len):
        frame  = signal_audio[i:i + frame_len]
        energy = np.mean(frame ** 2)
        zcr    = np.mean(np.abs(np.diff(np.sign(frame)))) / 2

        is_active = (energy > threshold) or \
                    (energy > threshold * 0.3 and zcr > zcr_thresh)

        if is_active:
            hangover_counter = hangover
        elif hangover_counter > 0:
            hangover_counter -= 1

        vad_mask[i:i + frame_len] = hangover_counter > 0

    return vad_mask


# ─────────────────────────────────────────────
# STEP 3 — NLMS ADAPTIVE FILTER
# ─────────────────────────────────────────────

def nlms_filter(d, x, vad_mask, cfg):
    """
    Normalized Least Mean Squares adaptive filter with VAD-gated updates.

    d(n)    = main mic signal (speech + noise)
    x(n)    = reference mic signal (noise only)
    vad     = speech activity mask — weights frozen when True

    Uses circular buffer instead of np.roll for efficiency.
    """
    L       = cfg["filter_length"]
    mu      = cfg["mu"]
    delta   = cfg["delta"]

    N        = len(d)
    w        = np.zeros(L)
    x_buffer = np.zeros(L)
    buf_idx  = 0
    e        = np.zeros(N)
    offsets  = np.arange(L)

    w_history            = []
    weight_save_interval = cfg["fs"] // 10

    print_ok(f"Filter length: {L} taps")
    print_ok(f"Step size μ: {mu}")
    print_ok(f"Processing {N} samples ({N/cfg['fs']:.1f} seconds)...")

    for n in range(N):
        x_buffer[buf_idx] = x[n]
        idx     = (buf_idx - offsets) % L
        x_frame = x_buffer[idx]

        y_hat = np.dot(w, x_frame)
        e[n]  = d[n] - y_hat

        if not vad_mask[n]:
            norm = delta + np.dot(x_frame, x_frame)
            w    = w + (mu * e[n] * x_frame) / norm

        buf_idx = (buf_idx + 1) % L

        if n % weight_save_interval == 0:
            w_history.append(w.copy())

        if n % (cfg["fs"] * 5) == 0 and n > 0:
            print_ok(f"  Processed {n/cfg['fs']:.0f}s / {N/cfg['fs']:.0f}s")

    return e, np.array(w_history), w


# ─────────────────────────────────────────────
# STEP 4 — NOTCH FILTER
# ─────────────────────────────────────────────

def notch_filter(audio, fs, freq, Q):
    """
    IIR notch filter to remove a single tonal frequency.

    freq : target frequency in Hz
    Q    : quality factor
             Q=60 → ~25 Hz wide  (narrow, speech-safe — use for 1500 Hz in F2 range)
             Q=40 → ~37 Hz wide  (moderate — use for 3000 Hz above main formants)
             Q=15 → ~100 Hz wide (broad — risk of audible speech artefacts)

    Applied after NLMS so the reference signal used for adaptive cancellation
    is unmodified. Applied before spectral subtraction so the post-filter
    operates on a cleaner spectrum with the tonal peaks already removed.
    """
    from scipy.signal import iirnotch, sosfilt, tf2sos
    b, a = iirnotch(freq / (fs / 2), Q)
    sos  = tf2sos(b, a)
    return sosfilt(sos, audio)


def apply_notch_filters(audio, fs, cfg):
    """Apply all configured notch filters in sequence."""
    freqs = cfg.get("notch_freqs", [1500, 3000])
    qs    = cfg.get("notch_qs",    [60,   40])

    for freq, Q in zip(freqs, qs):
        audio = notch_filter(audio, fs, freq, Q)
        print_ok(f"Notch applied: {freq} Hz, Q={Q}  "
                 f"(bandwidth ≈ {freq/Q:.0f} Hz)")

    return audio


# ─────────────────────────────────────────────
# STEP 5 — SPECTRAL SUBTRACTION
# ─────────────────────────────────────────────

def spectral_subtraction(audio, fs, noise_start=4.0,
                         noise_estimate_duration=1.0,
                         alpha=1.0, beta=0.05):
    """
    Spectral subtraction to reduce residual broadband noise floor.

    Estimates noise from a post-convergence window (after NLMS has settled)
    rather than the start of the signal where NLMS weights are still at zero.

    noise_start             : seconds into signal to begin noise estimation
    noise_estimate_duration : seconds to average for noise PSD estimate
    alpha                   : over-subtraction factor
    beta                    : spectral floor (prevents musical noise)
    """
    frame_len = 512
    hop_len   = 256

    noise_start_frame = int(noise_start * fs / hop_len)
    noise_end_frame   = noise_start_frame + int(noise_estimate_duration * fs / hop_len)

    f, t, stft    = signal.stft(audio, fs=fs, nperseg=frame_len,
                                 noverlap=frame_len - hop_len)
    magnitude     = np.abs(stft)
    phase         = np.angle(stft)

    noise_mag       = np.mean(magnitude[:, noise_start_frame:noise_end_frame],
                               axis=1, keepdims=True)
    magnitude_clean = np.maximum(magnitude - alpha * noise_mag, beta * noise_mag)

    stft_clean  = magnitude_clean * np.exp(1j * phase)
    _, audio_clean = signal.istft(stft_clean, fs=fs, nperseg=frame_len,
                                   noverlap=frame_len - hop_len)
    return audio_clean[:len(audio)]


def wiener_postfilter(audio, fs, noise_start=4.0,
                      noise_estimate_duration=2.0,
                      alpha_gain=0.85, gain_floor=0.15):
    """
    Wiener post-filter with temporal gain smoothing.

    alpha_gain  : smoothing coefficient for gain across frames (0.85 = ~6 frames)
                  higher = smoother gain = less musical noise, less suppression
    gain_floor  : minimum gain per bin — prevents spectral holes
                  0.15 = -16 dB max suppression (was 0.0 = infinite suppression)
    noise_start : defer noise estimate to after NLMS convergence
    """
    frame_size = 512
    hop        = 256

    nf0 = int(noise_start * fs / hop)
    nf1 = nf0 + int(noise_estimate_duration * fs / hop)

    _, _, Zxx = signal.stft(audio, fs=fs, nperseg=frame_size,
                             noverlap=frame_size - hop)
    power     = np.abs(Zxx) ** 2
    K, L      = power.shape
    nf1       = min(nf1, L)

    noise_est   = np.mean(power[:, nf0:nf1], axis=1, keepdims=True)
    noise_est   = np.maximum(noise_est, 1e-12)

    # Instantaneous Wiener gain
    snr_est     = np.maximum(power / noise_est - 1, 0)
    gain_inst   = snr_est / (snr_est + 1)
    gain_inst   = np.maximum(gain_inst, gain_floor)

    # Temporal smoothing across frames — eliminates frame-to-frame flapping
    gain_smooth = np.zeros_like(gain_inst)
    gain_smooth[:, 0] = gain_inst[:, 0]
    for l in range(1, L):
        gain_smooth[:, l] = (alpha_gain * gain_smooth[:, l - 1]
                             + (1 - alpha_gain) * gain_inst[:, l])

    _, audio_clean = signal.istft(gain_smooth * Zxx, fs=fs,
                                   nperseg=frame_size,
                                   noverlap=frame_size - hop)
    return audio_clean[:len(audio)]

# ─────────────────────────────────────────────
# STEP 6 — PLOTTING
# ─────────────────────────────────────────────

def plot_time_domain(speech, d, x, e, fs, output_dir):
    """Plot time domain signals for all 4 channels."""
    fig, axes = plt.subplots(4, 1, figsize=(14, 10))
    fig.patch.set_facecolor('#0d1117')

    colors  = ['#58a6ff', '#ff7b72', '#3fb950', '#e3b341']
    labels  = [
        'Clean Speech (reference)',
        'Main Mic — Speech + Motor Noise',
        'Reference Mic — Motor Noise Only',
        'NLMS Output — Cleaned Signal'
    ]
    signals = [speech, d, x, e]
    t = np.arange(len(speech)) / fs

    for ax, sig, color, label in zip(axes, signals, colors, labels):
        ax.plot(t, sig, color=color, linewidth=0.5, alpha=0.9)
        ax.set_ylabel(label, color='#8b949e', fontsize=9)
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#8b949e')
        for spine in ax.spines.values():
            spine.set_color('#30363d')
        ax.grid(True, color='#21262d', linewidth=0.5)

    axes[-1].set_xlabel('Time (seconds)', color='#8b949e')
    fig.suptitle('Time Domain — 2-Mic NLMS Drone Audio Enhancement',
                 color='#f0f6fc', fontsize=13, fontweight='bold', y=0.98)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '01_signals_time.png'),
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print_ok("Saved: 01_signals_time.png")


def plot_fft_comparison(speech, d, e_nlms, e_final, fs, output_dir):
    """Plot FFT comparison — before and after each processing stage."""
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    fig.patch.set_facecolor('#0d1117')

    signals = [speech, d, e_nlms, e_final]
    labels  = [
        'Clean Speech (reference)',
        'Main Mic — Noisy Input',
        'After NLMS',
        'After NLMS + Notch + Spectral Sub'
    ]
    colors = ['#58a6ff', '#ff7b72', '#3fb950', '#e3b341']

    for ax, sig, label, color in zip(axes.flat, signals, labels, colors):
        freqs  = np.fft.rfftfreq(len(sig), 1/fs)
        mag    = np.abs(np.fft.rfft(sig))
        mag_db = 20 * np.log10(mag + 1e-9)

        ax.plot(freqs, mag_db, color=color, linewidth=0.8, alpha=0.9)
        ax.set_title(label, color='#f0f6fc', fontsize=10, fontweight='bold')
        ax.set_xlabel('Frequency (Hz)', color='#8b949e', fontsize=8)
        ax.set_ylabel('Magnitude (dB)', color='#8b949e', fontsize=8)
        ax.set_xlim(0, fs//2)
        ax.set_ylim(-20, 120)
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#8b949e', labelsize=7)
        for spine in ax.spines.values():
            spine.set_color('#30363d')
        ax.grid(True, color='#21262d', linewidth=0.5)

    fig.suptitle('FFT Comparison — Processing Stages',
                 color='#f0f6fc', fontsize=13, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '02_fft_comparison.png'),
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print_ok("Saved: 02_fft_comparison.png")


def plot_spectrogram(audio, fs, title, filename, output_dir):
    """Plot spectrogram of a signal."""
    fig, ax = plt.subplots(figsize=(14, 5))
    fig.patch.set_facecolor('#0d1117')

    f, t, Sxx = signal.spectrogram(audio, fs=fs, nperseg=512, noverlap=256)
    Sxx_db    = 10 * np.log10(Sxx + 1e-12)

    im = ax.pcolormesh(t, f, Sxx_db, shading='gouraud',
                       cmap='inferno', vmin=-80, vmax=0)
    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('Power (dB)', color='#8b949e')
    cbar.ax.yaxis.label.set_color('#8b949e')

    ax.set_ylabel('Frequency (Hz)', color='#8b949e')
    ax.set_xlabel('Time (seconds)', color='#8b949e')
    ax.set_ylim(0, 4000)
    ax.set_title(title, color='#f0f6fc', fontsize=12, fontweight='bold')
    ax.set_facecolor('#161b22')
    ax.tick_params(colors='#8b949e')
    for spine in ax.spines.values():
        spine.set_color('#30363d')

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, filename),
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print_ok(f"Saved: {filename}")


def plot_snr_summary(snr_values, output_dir):
    """Bar chart showing SNR at each pipeline stage."""
    fig, ax = plt.subplots(figsize=(10, 6))
    fig.patch.set_facecolor('#0d1117')

    stages = list(snr_values.keys())
    values = list(snr_values.values())
    colors = ['#ff7b72', '#f0883e', '#ffa657', '#3fb950']

    bars = ax.bar(stages, values, color=colors[:len(stages)],
                  width=0.5, edgecolor='#30363d', linewidth=1.2)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
                f'{val:.1f} dB', ha='center', va='bottom',
                color='#f0f6fc', fontsize=11, fontweight='bold')

    ax.axhline(y=8,  color='#3fb950', linestyle='--', linewidth=1.5,
               alpha=0.7, label='Target minimum (8 dB)')
    ax.axhline(y=12, color='#58a6ff', linestyle='--', linewidth=1.5,
               alpha=0.7, label='Target maximum (12 dB)')

    ax.set_ylabel('Segmental SNR (dB)', color='#8b949e', fontsize=11)
    ax.set_title('SNR Improvement — Pipeline Stages',
                 color='#f0f6fc', fontsize=13, fontweight='bold')
    ax.set_facecolor('#161b22')
    ax.tick_params(colors='#8b949e', labelsize=9)
    ax.tick_params(axis='x', labelrotation=10)
    for spine in ax.spines.values():
        spine.set_color('#30363d')
    ax.grid(True, axis='y', color='#21262d', linewidth=0.5)
    ax.legend(facecolor='#161b22', edgecolor='#30363d',
              labelcolor='#8b949e', fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '05_snr_summary.png'),
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print_ok("Saved: 05_snr_summary.png")


def plot_vad_mask(speech, vad_mask, fs, output_dir):
    """Plot VAD mask overlaid on speech signal."""
    fig, axes = plt.subplots(2, 1, figsize=(14, 6))
    fig.patch.set_facecolor('#0d1117')

    t = np.arange(len(speech)) / fs

    axes[0].plot(t, speech, color='#58a6ff', linewidth=0.5)
    axes[0].set_title('Main Mic Signal', color='#f0f6fc', fontsize=10)

    axes[1].fill_between(t, vad_mask.astype(float),
                          color='#3fb950', alpha=0.7, label='Speech detected')
    axes[1].set_title('VAD Mask — Green = Speech (weights frozen)',
                      color='#f0f6fc', fontsize=10)
    axes[1].set_ylim(-0.1, 1.3)
    axes[1].set_xlabel('Time (seconds)', color='#8b949e')

    for ax in axes:
        ax.set_facecolor('#161b22')
        ax.tick_params(colors='#8b949e')
        for spine in ax.spines.values():
            spine.set_color('#30363d')
        ax.grid(True, color='#21262d', linewidth=0.5)

    fig.suptitle('Voice Activity Detection',
                 color='#f0f6fc', fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, '06_vad_mask.png'),
                dpi=150, bbox_inches='tight', facecolor='#0d1117')
    plt.close()
    print_ok("Saved: 06_vad_mask.png")


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def main():
    cfg = CONFIG
    fs  = cfg["fs"]
    output_dir = cfg["output_dir"]
    os.makedirs(output_dir, exist_ok=True)

    # ── Load Audio ──────────────────────────────
    print_header("STEP 1 — Loading Audio Files")

    if not os.path.exists(cfg["drone_noise_path"]):
        print(f"\n  ERROR: {cfg['drone_noise_path']} not found.")
        print("  Download a quadcopter WAV from freesound.org and place it here.")
        sys.exit(1)

    if not os.path.exists(cfg["clean_speech_path"]):
        print(f"\n  ERROR: {cfg['clean_speech_path']} not found.")
        print("  Record 30 seconds of your voice and save as clean_speech.wav")
        sys.exit(1)

    print_step("Loading drone noise...")
    drone_noise = load_and_resample(cfg["drone_noise_path"], fs)
    print_ok(f"Duration: {len(drone_noise)/fs:.1f}s | Sample rate: {fs}Hz")

    print_step("Trimming leading silence from drone noise...")
    drone_noise = trim_leading_silence(drone_noise, fs)
    print_ok(f"Duration after trim: {len(drone_noise)/fs:.1f}s")

    print_step("Loading clean speech...")
    speech = load_and_resample(cfg["clean_speech_path"], fs)
    print_ok(f"Duration: {len(speech)/fs:.1f}s | Sample rate: {fs}Hz")

    # ── Match Lengths ────────────────────────────
    print_header("STEP 2 — Matching Audio Lengths")
    print_ok(f"Speech:      {len(speech)/fs:.1f}s")
    print_ok(f"Drone noise: {len(drone_noise)/fs:.1f}s")

    if cfg.get("truncate_to_shortest", True):
        min_len     = min(len(speech), len(drone_noise))
        speech      = speech[:min_len]
        drone_noise = drone_noise[:min_len]
        print_ok(f"Truncated both to shortest: {min_len/fs:.1f}s")
    else:
        speech, drone_noise = match_lengths(
            speech, drone_noise, fs,
            labels=("Clean speech", "Drone noise")
        )
        print_ok(f"Final matched length: {len(speech)/fs:.1f}s")

    # ── Simulate 2-Mic Setup ────────────────────
    print_header("STEP 3 — Simulating 2-Mic Setup")
    print_step("Generating synthetic main mic and reference mic signals...")

    d, x = simulate_two_mics(speech, drone_noise, cfg)
    print_ok(f"Main mic (d): speech_gain={cfg['speech_gain']}, noise_gain={cfg['noise_gain_main']}")
    print_ok(f"Reference mic (x): noise_gain={cfg['noise_gain_ref']}, delay={cfg['ref_delay_ms']}ms")
    print_ok(f"Speech leakage into reference: {cfg['speech_leakage']*100:.1f}%")

    sf.write(os.path.join(output_dir, 'main_mic.wav'), d, fs)
    sf.write(os.path.join(output_dir, 'reference_mic.wav'), x, fs)
    print_ok("Saved: main_mic.wav, reference_mic.wav")

    # ── VAD ─────────────────────────────────────
    print_header("STEP 4 — Voice Activity Detection")
    print_step("Pre-cancelling drone from main mic for VAD input...")

    # Rough pre-cancellation using scaled reference — just enough to make
    # speech frames clearly louder than noise-only frames for VAD
    x_scaled  = x * (cfg["noise_gain_main"] / cfg["noise_gain_ref"])
    d_for_vad = d - x_scaled
    print_ok("Applied pre-cancellation (reference scaled and subtracted)")

    d_hp = highpass_for_vad(d_for_vad, fs)
    print_ok("Applied 300 Hz high-pass filter")

    # Adaptive threshold from first 8s (guaranteed pure drone warm-up)
    warmup_samples = int(8 * fs)
    warmup_energy  = np.mean(d_hp[:warmup_samples] ** 2)
    cfg_vad = {**cfg, "vad_energy_threshold": warmup_energy * 1.5}
    print_ok(f"Drone warm-up energy:   {warmup_energy:.5f}")
    print_ok(f"Adaptive VAD threshold: {cfg_vad['vad_energy_threshold']:.5f}")

    print_step("Computing VAD mask (energy + zero-crossing rate)...")
    vad_mask = compute_vad_mask(d_hp, fs, cfg_vad)
    speech_fraction = np.mean(vad_mask) * 100
    print_ok(f"Speech detected: {speech_fraction:.1f}% of total duration")
    print_ok(f"Noise-only periods: {100-speech_fraction:.1f}% — available for NLMS adaptation")

    if speech_fraction > 80:
        print_warn("High speech fraction — consider using a longer drone-noise-only recording")

    # ── NLMS ─────────────────────────────────────
    print_header("STEP 5 — NLMS Adaptive Filtering")
    print_step("Running NLMS with VAD-gated weight updates...")

    e_nlms, w_history, w_final = nlms_filter(d, x, vad_mask, cfg)
    print_ok("NLMS complete")

    np.save(os.path.join(output_dir, 'nlms_weights_converged.npy'), w_final)
    print_ok("Saved converged weights: nlms_weights_converged.npy")

    sf.write(os.path.join(output_dir, 'nlms_output.wav'), e_nlms, fs)
    print_ok("Saved: nlms_output.wav")

    # ── Notch Filters ────────────────────────────
    print_header("STEP 6 — Notch Filters")
    print_step("Removing propeller harmonics identified from spectrogram...")
    print_ok("1500 Hz — primary harmonic (bright orange line in spectrogram)")
    print_ok("3000 Hz — secondary harmonic")

    e_notched = apply_notch_filters(e_nlms, fs, cfg)
    sf.write(os.path.join(output_dir, 'nlms_notched.wav'), e_notched, fs)
    print_ok("Saved: nlms_notched.wav")

    # ── Spectral Subtraction path ────────────────
    print_header("STEP 7A — Spectral Subtraction")
    print_step("Applying spectral subtraction to notched NLMS output...")
    print_ok("Noise estimated from 4.0–5.0s window (post NLMS convergence)")

    e_spec = spectral_subtraction(e_notched, fs, noise_start=4.0,
                                  noise_estimate_duration=1.0)
    sf.write(os.path.join(output_dir, 'final_spectral_sub.wav'), e_spec, fs)
    print_ok("Saved: final_spectral_sub.wav")

    # ── Wiener Post-filter path ──────────────────
    print_header("STEP 7B — Wiener Post-filter")
    print_step("Applying Wiener post-filter to notched NLMS output...")
    print_ok("Noise estimated from 1.0–5.0s window (pure drone warm-up)")

    e_wiener = wiener_postfilter(e_notched, fs,
                              noise_start=4.0,
                              noise_estimate_duration=2.0,
                              alpha_gain=0.85,
                              gain_floor=0.15)
    sf.write(os.path.join(output_dir, 'final_wiener.wav'), e_wiener, fs)
    print_ok("Saved: final_wiener.wav")

    # ── SNR Measurement ──────────────────────────
    print_header("STEP 8 — Numerical Metrics")

    metrics_noisy   = compute_all_metrics(speech, d, fs)
    metrics_nlms    = compute_all_metrics(speech, e_nlms, fs)
    metrics_notched = compute_all_metrics(speech, e_notched, fs)
    metrics_spec    = compute_all_metrics(speech, e_spec, fs)
    metrics_wiener  = compute_all_metrics(speech, e_wiener, fs)

    snr_noisy   = metrics_noisy["Seg-SNR (dB)"]
    snr_nlms    = metrics_nlms["Seg-SNR (dB)"]
    snr_notched = metrics_notched["Seg-SNR (dB)"]
    snr_spec    = metrics_spec["Seg-SNR (dB)"]
    snr_wiener  = metrics_wiener["Seg-SNR (dB)"]

    snr_values = {
        "Noisy":    snr_noisy,
        "NLMS":     snr_nlms,
        "Notched":  snr_notched,
        "Spec Sub": snr_spec,
        "Wiener":   snr_wiener,
    }

    print_metrics_table("Noisy Input",                   metrics_noisy)
    print_metrics_table("After NLMS",                    metrics_nlms)
    print_metrics_table("After NLMS + Notch",            metrics_notched)
    print_metrics_table("After NLMS + Notch + Spec Sub", metrics_spec)
    print_metrics_table("After NLMS + Notch + Wiener",   metrics_wiener)

    print(f"\n  ── Improvement Summary ──")
    print(f"  {'Metric':<20} {'NLMS Δ':>10} {'Notch Δ':>10} {'Spec Sub Δ':>11} {'Wiener Δ':>10}")
    print(f"  {'-'*65}")

    for k in metrics_noisy:
        if (isinstance(metrics_noisy[k], float) and
            isinstance(metrics_nlms[k], float) and
            isinstance(metrics_notched[k], float) and
            isinstance(metrics_spec[k], float) and
            isinstance(metrics_wiener[k], float)):
            d_nlms    = metrics_nlms[k]    - metrics_noisy[k]
            d_notched = metrics_notched[k] - metrics_noisy[k]
            d_spec    = metrics_spec[k]    - metrics_noisy[k]
            d_wiener  = metrics_wiener[k]  - metrics_noisy[k]
            print(f"  {k:<20} {d_nlms:+10.3f} {d_notched:+10.3f} "
                  f"{d_spec:+11.3f} {d_wiener:+10.3f}")

    # ── Plots ────────────────────────────────────
    print_header("STEP 9 — Generating Plots")

    plot_time_domain(speech, d, x, e_nlms, fs, output_dir)
    plot_fft_comparison(speech, d, e_nlms, e_spec, fs, output_dir)
    plot_spectrogram(d, fs, 'Spectrogram — Main Mic (Noisy)',
                     '03_spectrogram_main.png', output_dir)
    plot_spectrogram(e_spec, fs,
                     'Spectrogram — Spectral Sub Output',
                     '04a_spectrogram_specsub.png', output_dir)
    plot_spectrogram(e_wiener, fs,
                     'Spectrogram — Wiener Output',
                     '04b_spectrogram_wiener.png', output_dir)
    plot_snr_summary(snr_values, output_dir)
    plot_vad_mask(d, vad_mask, fs, output_dir)

    # ── Summary ──────────────────────────────────
    print_header("FEASIBILITY STUDY COMPLETE")
    print(f"""
  Results saved to: {os.path.abspath(output_dir)}

  Audio files:
    main_mic.wav               <- noisy input (listen to this first)
    nlms_output.wav            <- after NLMS adaptive filter
    nlms_notched.wav           <- after NLMS + notch filters
    final_spectral_sub.wav     <- after NLMS + notch + spectral subtraction
    final_wiener.wav           <- after NLMS + notch + Wiener post-filter
                                  (feed best result to DeepFilterNet2 next)

  Plots:
    01_signals_time.png         <- time domain comparison
    02_fft_comparison.png       <- FFT at each stage (vs spectral sub)
    03_spectrogram_main.png     <- noisy spectrogram
    04a_spectrogram_specsub.png <- spectral sub output spectrogram
    04b_spectrogram_wiener.png  <- Wiener output spectrogram
    05_snr_summary.png          <- SNR improvement bar chart (all stages)
    06_vad_mask.png             <- VAD detection visualization

  SNR Summary:
    Input:    {snr_noisy:.1f} dB
    NLMS:     {snr_nlms:.1f} dB  (+{snr_nlms - snr_noisy:.1f} dB)
    Notched:  {snr_notched:.1f} dB  (+{snr_notched - snr_noisy:.1f} dB)
    Spec Sub: {snr_spec:.1f} dB  (+{snr_spec - snr_noisy:.1f} dB)
    Wiener:   {snr_wiener:.1f} dB  (+{snr_wiener - snr_noisy:.1f} dB)

  Next step:
    Feed the better-sounding output into DeepFilterNet2:
    pip install deepfilternet
    deep-filter results/final_wiener.wav -o results/
    deep-filter results/final_spectral_sub.wav -o results/
    """)


if __name__ == "__main__":
    main()