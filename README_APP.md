# Drone Audio GCS - Qt desktop app (builds to a Windows .exe)

Live drone-mic feed over WiFi, cleaned with the repo's proven chain:

    ESP32 (I2S mics, TCP stream) -> Notch + adaptive filter + post-filter
        -> DPDFNet AI post-filter (YOUR finetuned .pth)
        -> graphs + playable / saveable audio logs

Real desktop app (PySide6, no browser/server), packaged with PyInstaller
into `DroneAudioQt.exe`. Classic NLMS is the default engine; the
frequency-block NLMS engine is one click away.

## Qt edition extras

- **Engines**: frequency-domain block NLMS (1024 taps, ~21x faster than
  time-domain) or classic NLMS; Geigel / coherence double-talk detection
  (self-calibrating, no tuned threshold); variable step size; wind-gust
  freeze + DC/low-cut conditioning.
- **Batch mode**: point at a folder → enhanced WAVs + one `metrics.csv`.
- **Compare tab**: two sessions side by side with metric + parameter diffs.
- **Airframe profiles**: save/load pipeline presets as JSON (`profiles/`).
- **PDF reports**: auto-generated per session from figures + metrics.
- **Live waterfall**: rolling spectrogram + level meter during capture.
- QtMultimedia playback (winsound fallback).

## Files

| File | Purpose |
|---|---|
| `drone_app_qt.py` | Qt desktop app (run / build this) |
| `qt_theme.py` | Dark GCS QSS theme + status pills/cards (no logic) |
| `esp32_client.py` | ESP32 WiFi TCP capture, chunked streaming, mono/stereo |
| `dsp_pipeline.py` | Classic engine: VAD-gated NLMS + notch + spec-sub/Wiener + post |
| `dsp_advanced.py` | Advanced engine: FBLMS + double-talk detection + VSS + wind/DC |
| `session_tools.py` | Batch folder→CSV, JSON airframe profiles, PDF reports |
| `ai_postfilter.py` | AI stage: finetuned `.pth` via torch, else base dpdfnet2 ONNX, else bypass |
| `app_plots.py` | results/-style figures (time, FFT, spectrograms, VAD, SNR bars) |
| `ESP32_FIRMWARE.ino` | Arduino sketch for the drone ESP32 (AP + TCP audio server) |
| `export_finetuned_to_onnx.py` | One-time `.pth` -> `.onnx` export (currently blocked, see its docstring) |
| `setup.bat` | Clone-and-run installer (venv + dependencies) |
| `build_exe_qt.bat` | One-click PyInstaller build (with verified excludes) |
| `requirements_qt.txt` | Python dependencies for the app |

## Run from source

```bat
pip install -r requirements_qt.txt
python drone_app_qt.py
```

Or `setup.bat` (clone-and-run: creates `.venv`, installs everything).

## Build the .exe

```bat
pip install -r requirements_qt.txt
build_exe_qt.bat
```

Output: `dist\DroneAudioQt\DroneAudioQt.exe` (onedir layout - most
failsafe on Windows, ~730 MB: CPU-torch + scipy + matplotlib; ~580 MB of
unrelated site-packages junk excluded — verified safe with a
full-workload harness during development). The first AI run downloads the base dpdfnet2 model
(~10 MB) to `%LOCALAPPDATA%\dpdfnet` if the finetuned path is unavailable.

A torch-free exe would need the `.pth` -> `.onnx` export, which is
currently blocked on torch 2.13 (evidence in `export_finetuned_to_onnx.py`).

## ESP32 setup (2-microphone feed)

1. Wire TWO INMP441 mics on one shared I2S bus (SCK=14, WS=15, SD=32):
   MAIN mic (camera side) L/R pin -> GND (LEFT ch = speech+noise),
   REF mic (motor arm) L/R pin -> 3V3 (RIGHT ch = noise only).
2. Flash `ESP32_FIRMWARE.ino`. The ESP32 hosts AP `DRONE_AUDIO`
   (password `drone1234`) at `192.168.4.1:8000`, streaming interleaved
   stereo L=main / R=ref.
3. On the laptop: join that WiFi, open the app (Channels is already
   `Stereo (main+ref)`), `Test link`, then `Capture live`. The NLMS
   stage uses the RIGHT channel as the noise reference for LEFT.

## Gain staging (firmware shift + app gain knob)

Firmware (`ESP32_FIRMWARE.ino`) reads I2S in **32-bit mode** (required —
the INMP441 always transmits 24-bit Philips frames) and converts with
`PCM_SHIFT`, default **16** (bit-exact, +0 dB). Measured through NLMS:

| Shift | Gain | Clipped samples | NLMS seg-SNR / STOI |
|---|---|---|---|
| 16 | +0 dB | 0% | −9.66 dB / 0.476 ✅ |
| 14 | +12 dB | 18% | floor / 0.481 |
| 13 | +18 dB | 50% | floor / 0.471 |
| 11 | +30 dB | 86% | floor / 0.438 |

Keep it at 16 on the drone (motors are hot; speech 30 dB below them still
sits ~50 dB above the 16-bit floor). Clipping destroys the linear
main/ref relationship NLMS needs and sprays harmonics into speech bands —
it is never beneficial, even "only on the noise". If a feed arrives quiet,
use the app's **Input gain dB** field instead: it boosts both mics equally
(preserves balance) and auto peak-limits at 0.99 full scale, so a boost can
never clip. Rule of thumb: noisy-stage card below ~−35 dBFS → add gain
until it sits around −25…−15 dBFS; already hot → leave at 0.

## App workflow

1. Get audio: `Capture live` (ESP32, with live waterfall) / `Load WAV...` /
   `Demo 2-mic` (built-in synthetic known mix, no sample files needed).
2. Pick an airframe profile (or defaults: classic NLMS) and tune options
   (engine, taps/block, DTD, VSS, wind freeze, notch, gain, post-filter, AI).
3. `RUN PIPELINE` (auto-saves session + PDF report).
4. Audio stages tab: play (QtMultimedia) + save each stage as WAV.
5. Graphs tab: time domain, FFT, spectrograms, VAD/DTD mask, SNR bars.
6. Metrics & log tab: every session auto-saves to
   `results_live\session_YYYYMMDD_HHMMSS\` (stage WAVs + PNGs +
   `metrics.json` + `notes.txt` + `report.pdf`).
7. Batch tab / Compare tab for folders and A/B session diffs.

Single-mic live feeds run notch + post-filter + AI (NLMS needs the
reference mic, so it is skipped with a notice). Stereo ESP32 streams
(main + ref) or the Demo mix run the full chain including NLMS.
