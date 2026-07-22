# Drone Audio Feed — Noise Reduction via AI

Speech enhancement for audio captured on/near a drone, where continuous
quadcopter motor noise dominates the signal. The project combines **classical
multi-microphone adaptive filtering** with a **deep-learning post-filter**, and
includes the tooling to record from hardware, build datasets, and evaluate
results.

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

## Repository layout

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
