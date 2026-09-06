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

1. **Classical DSP front-end** (`nlms+weiner_test.py`, `nlms_updates.py`)
   A 2-mic adaptive-cancellation pipeline:
   - **NLMS** (Normalized Least Mean Squares) adaptive filter to subtract the
     correlated motor noise using a reference mic
   - **Adaptive notch** filters to knock out narrowband rotor harmonics
   - **Spectral subtraction** and **Wiener** post-filters (compared head-to-head)
   - Optional MVDR beamforming and OM-LSA / VAD stages

2. **AI post-filter** (`DFN2_finetune/`)
   Fine-tuning of **DPDFNet** (a dual-path RNN speech-enhancement model at
   16 kHz) on drone-noise-corrupted speech, run on [Modal](https://modal.com).
   See [`DFN2_finetune/dfn_finetune.py`](DFN2_finetune/dfn_finetune.py).

Quality is measured with **STOI** (intelligibility), **SNR** improvement, and
optionally **DNSMOS**.

## Latest results (shipped)

20 s demo segment (10 s drone-only warm-up, then speech; 2-mic mix) through
the full chain — notch + NLMS + adaptive spec-sub + finetuned DPDFNet AI.
Headline, noisy → final: **+10.9 dB seg-SNR, +13.3 dB SI-SDR, STOI
0.656 → 0.735**. Full numbers: [`report_assets/demo_metrics_20s.json`](report_assets/demo_metrics_20s.json).

| Stage | Seg-SNR (dB) | SI-SDR (dB) | STOI |
|---|---|---|---|
| Noisy input | −9.79 | −14.11 | 0.656 |
| + NLMS + notch + spec-sub | −6.20 | −9.05 | 0.631 |
| + Finetuned AI | **+1.14** | **−0.80** | **0.735** |

![SNR improvement per stage](report_assets/fig06_snr_summary.png)

![Time-domain pipeline stages](report_assets/fig01_time_domain.png)

![Noisy input spectrogram](report_assets/fig03_spectrogram_noisy.png)
![Final AI output spectrogram](report_assets/fig04_spectrogram_final.png)

Gain staging is settled at firmware shift `>>16` (bit-exact); hotter
shifts clip and measure strictly worse — see the table in
[`REPORT_BRIEF.md`](REPORT_BRIEF.md#4-gain-staging-firmware-shift--app-gain-knob)
and [`report_assets/mic_gain_check.png`](report_assets/mic_gain_check.png).

![App dashboard](report_assets/app_dashboard_stages.png)

## New methods (Qt edition, DSP comparison)

Frequency-block NLMS (1024 taps) vs classic NLMS (256 taps), plus both
double-talk detectors — measured on a deterministic synthetic 2-mic
fixture with known speech activity (absolute STOI understated on
synthetic harmonic speech; trends are what matter):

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
[`report_assets/adv_metrics.json`](report_assets/adv_metrics.json).)

Double-talk freezing vs ground truth (freeze-during-speech /
freeze-during-noise): Geigel **0.86 / 0.01**, coherence **0.92 / 0.02** —
both self-calibrating, no tuned threshold. VSS relaxes 0.3 → 0.01 over a
run. Numbers: [`report_assets/adv_metrics.json`](report_assets/adv_metrics.json).

![Method comparison](report_assets/fig10_method_compare.png)

![DTD masks vs ground truth](report_assets/fig08_dtd_masks.png)

![Qt dashboard](report_assets/qt_dashboard_stages.png)

![Session compare](report_assets/qt_dashboard_compare.png)

The Qt app (`drone_app_qt.py`, classic NLMS by default) adds batch folder
mode, session compare, airframe JSON profiles, auto PDF reports, and a
live capture waterfall — see [`README_APP.md`](README_APP.md).

Give [`REPORT_BRIEF.md`](REPORT_BRIEF.md) + the [`report_assets/`](report_assets/)
folder to Claude to generate the full engineering report.

## Repository Layout

```mermaid
graph TD
    ROOT["NLMS+AI_test"] --> NLMS_TEST["nlms_test.py\nNLMS + Spectral Sub"]
    ROOT --> NLMS_WIENER["nlms+weiner_test.py\nFull Pipeline + Wiener"]
    ROOT --> NLMS_UP["nlms_updates.py\nIterative + DNSMOS"]
    ROOT --> CAP["sound_cap.py\nSerial PCM Capture"]
    ROOT --> CONV["audio_conv.py\nRAW to WAV"]
    ROOT --> TRIM["audio_trim.py\nAlign + Warm-up"]
    ROOT --> CONCAT["concat.py\nLibriSpeech FLAC to WAV"]
    ROOT --> DFN["DFN2_finetune/\nModal DPDFNet Fine-tuning"]
    ROOT --> RESULTS["results/\nPlots + Audio Output"]
    ROOT --> SEVEN7["777/\nLibriSpeech Samples"]

    style ROOT fill:#1a1b26,stroke:#7aa2f7,color:#c0caf5
    style RESULTS fill:#1a1b26,stroke:#565f89,color:#565f89
    style DFN fill:#1a1b26,stroke:#bb9af7,color:#bb9af7
```

| Path | Purpose |
|------|---------|
| `nlms+weiner_test.py` | Full NLMS + notch + spectral-sub vs Wiener feasibility pipeline |
| `nlms_test.py`, `nlms_updates.py` | NLMS experiments and iterations |
| `sound_cap.py` | Capture raw PCM audio over serial from the recording device |
| `audio_conv.py` | Convert captured `.raw` PCM to `.wav` |
| `audio_trim.py` | Trim / align drone-noise and speech clips, add noise-only warm-up |
| `concat.py` | Build a clean-speech clip by concatenating LibriSpeech `.flac` files |
| `DFN2_finetune/` | Modal fine-tuning pipeline for DPDFNet + data prep notebook |
| `results/` | Generated spectrograms, plots, and output audio (git-ignored) |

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

- Python 3.11+
- `numpy`, `scipy`, `soundfile`, `matplotlib`, `pystoi`, `pyserial`
- `modal` (for the AI fine-tuning stage)

```bash
pip install numpy scipy soundfile matplotlib pystoi pyserial modal
```

## Usage

**Capture audio from hardware** (streams PCM over serial, e.g. an ESP/MCU mic):

```bash
python sound_cap.py COM5 5      # port, seconds
python audio_conv.py            # recording.raw -> recording.wav
```

**Build the test signals** and run the classical pipeline:

```bash
python concat.py                # LibriSpeech .flac -> clean_speech.wav
python audio_trim.py            # align + warm-up the drone/speech clips
python nlms+weiner_test.py      # runs the pipeline, writes results/
```

**Fine-tune the AI post-filter** on Modal:

```bash
modal token new
modal run DFN2_finetune/dfn_finetune.py
```

## Notes

Audio files (`.wav`, `.flac`, `.raw`, `.npy`), the `777/` LibriSpeech sample set,
and the generated `results/` are excluded from version control via `.gitignore`
to keep the repository lightweight.
