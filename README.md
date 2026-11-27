# Drone Audio Feed — Noise Reduction via AI

Speech enhancement for audio captured on/near a drone, where continuous
quadcopter motor noise dominates the signal. The project combines **classical
multi-microphone adaptive filtering** with a **deep-learning post-filter**, and
includes the tooling to record from hardware, build datasets, and evaluate
results.

## System Architecture

```mermaid
flowchart TD
    subgraph HW["ESP32 Hardware"]
        MIC1["Main Mic\nSpeech + Noise"]
        MIC2["Reference Mic\nNoise Only"]
        I2S["Dual INMP441\n32-bit I2S Stereo"]
        MIC1 --> I2S
        MIC2 --> I2S
    end

    subgraph LINK["WiFi Link"]
        TCP["TCP Port 8000\nMAGIC Framed PCM"]
        I2S --> TCP
    end

    subgraph DSP["FBLMS Front-End"]
        COND["DC Block +\n60 Hz Low-Cut"]
        DTD["Double-Talk Detect\nGeigel or Coherence"]
        WIND["Wind-Gust\nFreeze"]
        FBLMS["FBLMS Filter\n1024 Taps VSS"]
        NOTCH["Notch Bank\n1450 1550 3000 Hz"]
        POST["Spec-Sub or Wiener\nHF Restore Compress"]
        TCP --> COND
        COND --> FBLMS
        COND --> DTD
        COND --> WIND
        DTD -->|freeze blocks| FBLMS
        WIND -->|freeze blocks| FBLMS
        FBLMS --> NOTCH
        NOTCH --> POST
    end

    subgraph AI2["AI Post-Filter"]
        DPDF["DPDFNet\nFinetuned PTH\nTorch CPU"]
        POST --> DPDF
    end

    subgraph OUT["Session Outputs"]
        WAV["Stage WAVs\nPlayable Saveable"]
        PNG["Graphs\nTime FFT Spec"]
        PDF["PDF Report\nmetrics.json"]
        DPDF --> WAV
        DPDF --> PNG
        POST --> PNG
        PNG --> PDF
    end
```

## Processing Pipeline

```mermaid
flowchart LR
    A["Stereo Capture\nWiFi WAV Demo"] --> B["Input Gain dB\nPeak Limited"]
    B --> C["DC Block +\n60 Hz Low-Cut"]
    C --> D["DTD Mask\nGeigel 2x"]
    D --> E["FBLMS 1024 Taps\nVSS 0.3 to 0.01"]
    E --> F["De-Emphasis"]
    F --> G["Notch Bank"]
    G --> H["Spec-Sub or Wiener\nHF Compress"]
    H --> I["DPDFNet AI\nFinetuned"]
    I --> J["Session Bundle\nWAV PNG PDF"]
```

## Approach

Two complementary stages:

1. **Adaptive DSP front-end** (`dsp_advanced.py`, the shipped engine)
   A 2-mic adaptive-cancellation pipeline:
   - **FBLMS** (frequency-domain block LMS, 1024 taps) to subtract the
     correlated motor noise using a reference mic — ~21x faster than
     time-domain NLMS with lower residual
   - **Double-talk detection** (self-calibrating Geigel or coherence) plus
     wind-gust freeze instead of an energy VAD with a tuned threshold
   - **Variable step size** (0.3 → 0.01) for fast convergence plus stability
   - **Adaptive notch** filters to knock out narrowband rotor harmonics
   - **Spectral subtraction** and **Wiener** post-filters (compared head-to-head)
   - DC blocker + 60 Hz low-cut conditioning, HF restore + compression
   - (`dsp_pipeline.py` now holds the shared pieces both stages reuse:
     notch/post-filters, WAV IO, and the STOI/SNR metrics)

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

Listen (30 s synthetic sample, GitHub plays these inline):
[pre-pipeline input](report_figures/sample_noisy.wav) →
[post-pipeline AI output](report_figures/sample_final_ai.wav).

![SNR improvement per stage](report_figures/fig06_snr_summary.png)

![Time-domain pipeline stages](report_figures/fig01_time_domain.png)

![Noisy input spectrogram](report_figures/fig03_spectrogram_noisy.png)
![Final AI output spectrogram](report_figures/fig04_spectrogram_final.png)

Gain staging is settled at firmware shift `>>16` (bit-exact) — hotter
shifts clip the drone feed and measure strictly worse (measured on the
pre-removal classic chain; the clipping conclusion is engine-independent):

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
    ROOT --> DSP["dsp_pipeline.py\nShared DSP Utils"]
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
| `dsp_pipeline.py` | Shared DSP pieces: notch/post-filters, WAV IO, metrics |
| `dsp_advanced.py` | Shipped engine: FBLMS + DTD + VSS + wind/DC |
| `session_tools.py` | Batch folder→CSV, JSON airframe profiles, PDF reports |
| `esp32_client.py` | WiFi TCP capture with chunked streaming (live waterfall) |
| `ai_postfilter.py` | DPDFNet runtime: finetuned `.pth` → base ONNX → bypass |
| `capture_audio.py` | CLI capture from the drone: writes `_noisy`, `_dsp`, `_dpdfnet` WAVs |
| `eval_metrics.py` | Reference-free metrics (levels, noise floor, DNSMOS) → `metrics/` |
| `tests/test_gui_headless.py` | Headless GUI test (no hardware): Load WAV, pipeline, simulated capture |
| `litewing_auto_demo/` + `litewing_audio_task.h` | LiteWing flight sketch + audio streamer task |
| `ESP32_FIRMWARE.ino` | Dual-INMP441 stereo streamer (32-bit I2S, shift >>16) |
| `DFN2_finetune/` | Modal fine-tuning pipeline for DPDFNet |
| `report_figures/` | Shipped result graphs + metrics (committed) |
| `setup.bat` / `requirements_qt.txt` / `build_exe_qt.bat` | Install / deps / exe build |

## FBLMS Algorithm

```mermaid
flowchart TD
    START["Init W = 0, Power = 0"] --> LOOP["For each 256-sample block"]
    LOOP --> FFT["FFT Reference Window\nN = 1024 + 256"]
    FFT --> OUT["Overlap-Save Output\nlast 256 of IFFT"]
    OUT --> ERR["e = d - y"]
    ERR --> DTD{"DTD or Gust\nFreeze?"}
    DTD -->|Frozen| NEXT["Keep W"]
    DTD -->|Adapt| GRAD["Constrained Gradient\nZero Last 256"]
    GRAD --> VSS["VSS Step\n0.3 to 0.01"]
    VSS --> UPD["W += mu FFT of g"]
    UPD --> NEXT
    NEXT --> LOOP
```

## Requirements

- Python 3.11+, PySide6 (see `requirements_qt.txt`, or just run `setup.bat`)
- `modal` (only for the AI fine-tuning stage)

## Usage

**Install and run the app:**

```bat
setup.bat                 # clone-and-run: venv + dependencies
python drone_app_qt.py    # Qt dashboard (FBLMS engine)
build_exe_qt.bat          # -> dist\DroneAudioQt\DroneAudioQt.exe
```

**In the app:** capture the stereo feed (or Demo 2-mic) → pick an
airframe profile → `RUN PIPELINE` → play/save stages, inspect graphs,
export the PDF. Batch folder mode and session compare live in their tabs.

**Three outputs per run:** `noisy` (main mic, unprocessed), `dsp_out`
(FBLMS + notch + post-filter only), and `ai_out` (the fine-tuned DPDFNet
alone on the noisy main mic). The intermediate stages are saved too.

**Your own recordings:** `Load WAV...` takes the drone's stereo capture
directly (left = main mic, right = reference mic; split automatically) or a
mono file plus an optional reference file, then runs the same pipeline.

**Live capture:** `Capture live` saves the raw stereo capture to
`results_live/captures/capture_<stamp>_noisy.wav` immediately; the
*Auto-run pipeline after capture* checkbox then runs DSP + DPDFNet.
The same flow is available on the command line:

```bat
python capture_audio.py --seconds 8     # -> *_noisy.wav, *_dsp.wav, *_dpdfnet.wav
```

**Backup AI backends** (not used by default; pick in the *AI backend*
dropdown or with `--ai-prefer`):

- `clearvoice` - ClearerVoice-Studio `MossFormerGAN_SE_16K`
  (`pip install clearvoice`, needs torch; bundled in the full exe built from
  the `.venv_cv` env with `PYEXE=.venv_cv\Scripts\python.exe`, weights in
  `checkpoints/` next to it; set `CLEARVOICE_MODEL` to change model).
- `reuse` - NVIDIA RE-USE GGUF through the audio.cpp runtime
  (`models/reuse-nemotronlabs-f32.gguf` + `tools/audio_cuda/`, CUDA build
  v0.9.6; falls back to CPU), run on the noisy main mic.
- `reuse_after_dsp` - **the default**: the DSP output, then RE-USE (10 s chunks,
  1 s overlap). This is the chain behind the `*_reuse.wav` sample and
  reproduces it bit-for-bit with factory DSP settings (1,024 taps, 256 block,
  mu 0.3 -> 0.01, Geigel 2.0, notches 1450/1550/3000 Hz with Q 30/30/40,
  spec-sub post-filter, +3 dB HF). Pick `auto` for DPDFNet instead. With the CLI it saves
  `*_dsp_reuse.wav`; in the app the AI row reads "DSP then RE-USE".

**Metrics** for any set of captures: `python eval_metrics.py` writes
`metrics/metrics.json|csv` and `summary.png` (no clean reference exists for
real drone audio, so levels, noise floor, and DNSMOS P.835 are used).

**Exe layout:** `build_exe_qt.bat` (set `DRONE_OUT` to change the output
folder) freezes the app and copies `DFN2_finetune/*.pth`,
`dpdfnet_repo/model/`, `models/` and `tools/audio_cuda/` next to the exe; the
exe looks for them there.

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
