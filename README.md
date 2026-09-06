# Drone Audio Feed — Noise Reduction via AI

Speech enhancement for audio captured on/near a drone, where continuous
quadcopter motor noise dominates the signal. The project combines **classical
multi-microphone adaptive filtering** with a **deep-learning post-filter**, and
includes the tooling to record from hardware, build datasets, and evaluate
results.

## System Architecture

```mermaid
flowchart TD
    subgraph Hardware["Hardware Capture"]
        MIC1["Main Mic\nSpeech + Noise"]
        MIC2["Reference Mic\nNoise Only"]
    end

    subgraph DSP["Classical DSP Front-End"]
        VAD["VAD\nVoice Activity Detection"]
        NLMS["NLMS Adaptive Filter\n256-tap mu=0.05"]
        NOTCH["Notch Filters\n1500 Hz + 3000 Hz"]
        SS{"Post-Filter Choice"}
        SPEC["Adaptive Spectral\nSubtraction"]
        WIENER["Wiener\nPost-Filter"]
        POST["HF Restore +\nCompression"]
    end

    subgraph AI["AI Post-Filter"]
        MODAL["Modal Platform"]
        DPDFNet["DPDFNet\nDual-Path RNN\n16 kHz"]
    end

    subgraph Metrics["Quality Metrics"]
        STOI_M["STOI\nIntelligibility"]
        SNR_M["SNR Improvement"]
        DNSMOS_M["DNSMOS P.835\nSIG / BAK / OVR"]
    end

    MIC1 --> NLMS
    MIC2 --> NLMS
    NLMS --> VAD
    VAD -->|freeze weights during speech| NLMS
    NLMS --> NOTCH
    NOTCH --> SS
    SS -->|Path A| SPEC
    SS -->|Path B| WIENER
    SPEC --> POST
    WIENER --> POST
    POST --> DPDFNet
    DPDFNet --> MODAL
    POST --> SNR_M
    SPEC --> STOI_M
    WIENER --> DNSMOS_M
```

## Processing Pipeline

```mermaid
flowchart LR
    A["Load Audio\n16 kHz"] --> B["Simulate\n2-Mic Setup"]
    B --> C["High-Pass\n300 Hz"]
    C --> D["VAD\nEnergy + ZCR"]
    D --> E["Pre-Emphasis\ncoeff 0.97"]
    E --> F["NLMS\nAdaptive Filter"]
    F --> G["De-Emphasis"]
    G --> H["Notch Filters\n1500 + 3000 Hz"]
    H --> I{"Spectral Sub\nor Wiener?"}
    I -->|A: Aggressive| J["Adaptive Spec Sub\nalpha per band"]
    I -->|B: Smooth| K["Wiener Filter\ngain = SNR / (SNR+1)"]
    J --> L["HF Restore\n+3 dB at 3 kHz"]
    L --> M["Compression\n4:1 ratio"]
    K --> M
    M --> N["Output WAV\n+ Plots + Metrics"]
```

## Approach

Two complementary stages:

1. **Classical DSP front-end** (`dsp_pipeline.py`, default engine)
   A 2-mic adaptive-cancellation pipeline:
   - **NLMS** (Normalized Least Mean Squares) adaptive filter to subtract the
     correlated motor noise using a reference mic
   - **Adaptive notch** filters to knock out narrowband rotor harmonics
   - **Spectral subtraction** and **Wiener** post-filters (compared head-to-head)
   - VAD-gated updates, HF restore + compression
   - Advanced alternative (`dsp_advanced.py`): 1024-tap frequency-block NLMS,
     self-calibrating Geigel/coherence double-talk detection, variable step
     size, wind-gust freeze + DC/low-cut conditioning

2. **AI post-filter** (`DFN2_finetune/`)
   Fine-tuning of **DPDFNet** (a dual-path RNN speech-enhancement model at
   16 kHz) on drone-noise-corrupted speech, run on [Modal](https://modal.com).
   See [`DFN2_finetune/dfn_finetune.py`](DFN2_finetune/dfn_finetune.py).

Quality is measured with **STOI** (intelligibility), **SNR** improvement, and
optionally **DNSMOS**.

## Latest results (shipped engine)

Deterministic synthetic 2-mic fixture (12 s, known speech activity) through
the shipped chain — FBLMS + Geigel + notch + adaptive spec-sub + finetuned
DPDFNet AI. Headline, noisy → final: **seg-SNR 0.39 → 2.79, STOI
0.237 → 0.313** (STOI understated on synthetic harmonic speech; trends
valid). Full numbers:
[`report_figures/demo_metrics_20s.json`](report_figures/demo_metrics_20s.json).

| Stage | Seg-SNR (dB) | STOI | Level (dBFS) |
|---|---|---|---|
| Noisy input | 0.39 | 0.237 | −11.4 |
| + FBLMS + notch | −0.05 | 0.238 | −11.2 |
| + DSP post-filter | 3.53 | 0.283 | −16.3 |
| + Finetuned AI | **2.79** | **0.313** | −22.0 |

![SNR improvement per stage](report_figures/fig06_snr_summary.png)

![Time-domain pipeline stages](report_figures/fig01_time_domain.png)

![Noisy input spectrogram](report_figures/fig03_spectrogram_noisy.png)
![Final AI output spectrogram](report_figures/fig04_spectrogram_final.png)

Gain staging is settled at firmware shift `>>16` (bit-exact) — hotter
shifts clip the drone feed and measure strictly worse through NLMS:

| Shift | Gain | Clipped | NLMS seg-SNR / STOI |
|---|---|---|---|
| 16 | +0 dB | 0% | −9.66 dB / 0.476 ✅ |
| 14 | +12 dB | 18% | floor / 0.481 |
| 13 | +18 dB | 50% | floor / 0.471 |
| 11 | +30 dB | 86% | floor / 0.438 |

![Clipped vs clean firmware shift](report_figures/mic_gain_check.png)

![App dashboard](report_figures/qt_dashboard_stages.png)

## Why advanced-only (method comparison)

Frequency-block NLMS (1024 taps) vs classic NLMS (256 taps), plus both
double-talk detectors — measured on a deterministic synthetic 2-mic
fixture with known speech activity (absolute STOI understated on
synthetic harmonic speech; trends are what matter). Classic lost on
every metric at 5x the runtime, so the app ships the FBLMS engine only:

| Method | DSP-out seg-SNR | DSP-out STOI | DSP time (12 s audio) |
|---|---|---|---|
| Noisy input | 0.39 | 0.237 | — |
| Classic NLMS (256 taps) | 2.06 | 0.260 | 1.4 s |
| FBLMS + Geigel (1024 taps) | 3.53 | 0.283 | 0.3 s |
| FBLMS + coherence (1024 taps) | **4.22** | **0.317** | 0.3 s |

With the finetuned AI post-filter on each chain (rank order preserved):

| Chain | +AI seg-SNR | +AI STOI | AI time |
|---|---|---|---|
| Classic + AI | 1.64 | 0.304 | 3.2 s |
| FBLMS + Geigel + AI | 2.79 | 0.313 | 1.2 s |
| FBLMS + coherence + AI | **3.10** | **0.339** | 1.5 s |

(On synthetic speech the AI trades pointwise SNR for intelligibility —
STOI rises on every chain while seg-SNR dips vs DSP-only; the method
ranking holds at both stages. Numbers:
[`report_figures/adv_metrics.json`](report_figures/adv_metrics.json).)

Double-talk freezing vs ground truth (freeze-during-speech /
freeze-during-noise): Geigel **0.86 / 0.01**, coherence **0.92 / 0.02** —
both self-calibrating, no tuned threshold. VSS relaxes 0.3 → 0.01 over a
run. Numbers: [`report_figures/adv_metrics.json`](report_figures/adv_metrics.json).

![Method comparison](report_figures/fig10_method_compare.png)

![DTD masks vs ground truth](report_figures/fig08_dtd_masks.png)

![Qt dashboard](report_figures/qt_dashboard_stages.png)

![Session compare](report_figures/qt_dashboard_compare.png)

The Qt app (`drone_app_qt.py`, FBLMS engine) adds batch folder
mode, session compare, airframe JSON profiles, auto PDF reports, and a
live capture waterfall.

The [`report_figures/`](report_figures/) folder holds every graph +
metrics JSON for the final report.

## Repository Layout

```mermaid
graph TD
    ROOT["NLMS+AI_test"] --> APP["drone_app_qt.py\nQt GCS Dashboard"]
    ROOT --> DSP["dsp_pipeline.py\nClassic NLMS Engine"]
    ROOT --> DSPA["dsp_advanced.py\nFBLMS + DTD Engine"]
    ROOT --> SESS["session_tools.py\nBatch + Profiles + PDF"]
    ROOT --> CAP["esp32_client.py\nWiFi Capture"]
    ROOT --> AI["ai_postfilter.py\nDPDFNet Runtime"]
    ROOT --> DFN["DFN2_finetune/\nModal DPDFNet Fine-tuning"]
    ROOT --> FIGS["report_figures/\nShipped Result Graphs"]
    ROOT --> FW["ESP32_FIRMWARE.ino\nDrone Firmware"]

    style ROOT fill:#1a1b26,stroke:#7aa2f7,color:#c0caf5
    style APP fill:#1a1b26,stroke:#3fb950,color:#3fb950
    style FIGS fill:#1a1b26,stroke:#565f89,color:#565f89
    style DFN fill:#1a1b26,stroke:#bb9af7,color:#bb9af7
```

| Path | Purpose |
|------|---------|
| `drone_app_qt.py` (+ `qt_theme.py`) | Qt dashboard: capture, pipeline, batch, compare, PDF |
| `dsp_pipeline.py` | Classic engine: VAD-gated NLMS + notch + spec-sub/Wiener |
| `dsp_advanced.py` | Advanced engine: FBLMS + DTD + VSS + wind/DC |
| `session_tools.py` | Batch folder→CSV, JSON airframe profiles, PDF reports |
| `esp32_client.py` | WiFi TCP capture with chunked streaming (live waterfall) |
| `ai_postfilter.py` | DPDFNet runtime: finetuned `.pth` → base ONNX → bypass |
| `ESP32_FIRMWARE.ino` | Dual-INMP441 stereo streamer (32-bit I2S, shift >>16) |
| `DFN2_finetune/` | Modal fine-tuning pipeline for DPDFNet |
| `report_figures/` | Shipped result graphs + metrics (committed) |
| `setup.bat` / `requirements_qt.txt` / `build_exe_qt.bat` | Install / deps / exe build |

## NLMS Algorithm

```mermaid
flowchart TD
    START["Initialize w = 0, buffer = 0"] --> LOOP["For each sample n"]
    LOOP --> WRITE["x_buffer writes x_n"]
    WRITE --> ESTIMATE["y_hat = w dot x_frame"]
    ESTIMATE --> ERROR["e_n = d_n - y_hat"]
    ERROR --> CHECK{"VAD[n]?"}
    CHECK -->|Speech active| FREEZE["Skip weight update"]
    CHECK -->|Noise only| UPDATE["w += mu * e_n * x / (delta + ||x||2)"]
    FREEZE --> NEXT["Advance buffer index"]
    UPDATE --> NEXT
    NEXT --> LOOP
```

## Requirements

- Python 3.11+, PySide6 (see `requirements_qt.txt`, or just run `setup.bat`)
- `modal` (only for the AI fine-tuning stage)

## Usage

**Install and run the app:**

```bat
setup.bat                 # clone-and-run: venv + dependencies
python drone_app_qt.py    # Qt dashboard (classic NLMS default)
build_exe_qt.bat          # -> dist\DroneAudioQt\DroneAudioQt.exe
```

**In the app:** capture the stereo feed (or Demo 2-mic) → pick an
airframe profile → `RUN PIPELINE` → play/save stages, inspect graphs,
export the PDF. Batch folder mode and session compare live in their tabs.

**Fine-tune the AI post-filter** on Modal:

```bash
modal token new
modal run DFN2_finetune/dfn_finetune.py
```

## Notes

Audio files (`.wav`, `.flac`, `.raw`, `.npy`), session logs
(`results_live/`), the exe build (`dist/`), models (`.pth`/`.onnx`), and
the local `dpdfnet_repo/` checkout are excluded from version control via
`.gitignore`. The curated graphs in `report_figures/` are committed.
