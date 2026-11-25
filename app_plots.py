"""Matplotlib figure factories in the repo's results/ style (dark theme).

Each function returns a matplotlib Figure, which the Tkinter app embeds with
FigureCanvasTkAgg. No pyplot state, no saving - the app handles that.
"""

import matplotlib
matplotlib.use("Agg")
from matplotlib.figure import Figure
import numpy as np
from scipy import signal as scipy_signal

BG, PANEL, GRID, TXT, DIM = ("#0d1117", "#161b22", "#21262d",
                             "#f0f6fc", "#8b949e")


def _style(fig, axes):
    fig.patch.set_facecolor(BG)
    if not isinstance(axes, (list, tuple, np.ndarray)):
        axes = [axes]
    for ax in np.ravel(list(axes)):
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=DIM, labelsize=8)
        for s in ax.spines.values():
            s.set_color("#30363d")
        ax.grid(True, color=GRID, linewidth=0.5)
        ax.title.set_color(TXT)
        ax.xaxis.label.set_color(DIM)
        ax.yaxis.label.set_color(DIM)


def fig_time_domain(stages, fs):
    stages = stages or {}
    order = [k for k in ("noisy", "nlms", "notched", "dsp_out", "ai_out",
                                "reuse_out")
             if k in stages and np.asarray(stages[k]).size]
    colors = ["#ff7b72", "#f0883e", "#ffa657", "#3fb950", "#58a6ff",
              "#d2a8ff"]
    names = {"noisy": "Main mic - noisy input", "nlms": "After NLMS",
             "notched": "After NLMS + notch",
             "dsp_out": "After DSP post-filter", "ai_out": "DPDFNet only",
             "reuse_out": "RE-USE"}
    fig = Figure(figsize=(10, 2.2 * max(len(order), 1) + 1), dpi=100)
    axs = fig.subplots(len(order), 1)
    if len(order) == 1:
        axs = [axs]
    for ax, key, c in zip(axs, order, colors):
        sig = stages[key]
        t = np.arange(len(sig)) / fs
        ax.plot(t, sig, color=c, linewidth=0.5)
        ax.set_ylabel(names.get(key, key), color=DIM, fontsize=8)
    axs[-1].set_xlabel("Time (s)")
    fig.suptitle("Time domain - pipeline stages", color=TXT, fontsize=11,
                 fontweight="bold")
    _style(fig, axs)
    fig.tight_layout()
    return fig


def fig_fft_comparison(stages, fs):
    order = [k for k in ("noisy", "nlms", "dsp_out", "ai_out", "reuse_out")
             if k in stages][:4]
    while len(order) < 4:
        order.append(order[-1])
    labels = {"noisy": "Noisy input", "nlms": "After NLMS",
              "dsp_out": "After DSP post-filter", "ai_out": "DSP + DPDFNet",
             "reuse_out": "RE-USE"}
    colors = ["#ff7b72", "#f0883e", "#3fb950", "#58a6ff"]
    fig = Figure(figsize=(10, 6), dpi=100)
    axs = fig.subplots(2, 2)
    for ax, key, c in zip(axs.flat, order, colors):
        sig = stages[key]
        freqs = np.fft.rfftfreq(len(sig), 1.0 / fs)
        mag = 20 * np.log10(np.abs(np.fft.rfft(sig)) + 1e-9)
        ax.plot(freqs, mag, color=c, linewidth=0.8)
        ax.set_title(labels.get(key, key), fontsize=9)
        ax.set_xlabel("Frequency (Hz)")
        ax.set_ylabel("Magnitude (dB)")
        ax.set_xlim(0, fs // 2)
    fig.suptitle("FFT comparison - processing stages", color=TXT,
                 fontsize=11, fontweight="bold")
    _style(fig, axs)
    fig.tight_layout()
    return fig


def fig_spectrogram(audio, fs, title, ylim=4000):
    fig = Figure(figsize=(10, 3.6), dpi=100)
    ax = fig.subplots(1, 1)
    f, t, Sxx = scipy_signal.spectrogram(np.asarray(audio), fs=fs,
                                         nperseg=512, noverlap=256)
    im = ax.pcolormesh(t, f, 10 * np.log10(Sxx + 1e-12),
                       shading="gouraud", cmap="inferno", vmin=-80, vmax=0)
    cb = fig.colorbar(im, ax=ax)
    cb.set_label("Power (dB)", color=DIM)
    ax.set_ylabel("Frequency (Hz)")
    ax.set_xlabel("Time (s)")
    ax.set_ylim(0, ylim)
    ax.set_title(title, fontsize=10)
    _style(fig, ax)
    fig.tight_layout()
    return fig


def fig_vad_mask(audio, vad, fs):
    fig = Figure(figsize=(10, 3.6), dpi=100)
    axs = fig.subplots(2, 1)
    n = min(len(audio), len(vad))
    audio, vad = np.asarray(audio)[:n], np.asarray(vad)[:n]
    t = np.arange(n) / fs
    axs[0].plot(t, audio, color="#58a6ff", linewidth=0.5)
    axs[0].set_title("Main mic signal", fontsize=9)
    axs[1].fill_between(t, np.asarray(vad, dtype=float), color="#3fb950",
                        alpha=0.7)
    axs[1].set_title("VAD mask - green = speech (NLMS frozen)", fontsize=9)
    axs[1].set_ylim(-0.1, 1.3)
    axs[1].set_xlabel("Time (s)")
    fig.suptitle("Voice activity detection", color=TXT, fontsize=11,
                 fontweight="bold")
    _style(fig, axs)
    fig.tight_layout()
    return fig


def fig_metric_bars(values, ylabel="Segmental SNR (dB)",
                    title="Quality per stage"):
    fig = Figure(figsize=(8, 4), dpi=100)
    ax = fig.subplots(1, 1)
    keys = list(values.keys())
    vals = [values[k] for k in keys]
    colors = ["#ff7b72", "#f0883e", "#ffa657", "#3fb950", "#58a6ff"]
    bars = ax.bar(keys, vals, color=colors[:len(keys)], width=0.5,
                  edgecolor="#30363d")
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height(),
                f"{v:.1f}", ha="center", va="bottom", color=TXT,
                fontsize=9, fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=10)
    _style(fig, ax)
    fig.tight_layout()
    return fig
