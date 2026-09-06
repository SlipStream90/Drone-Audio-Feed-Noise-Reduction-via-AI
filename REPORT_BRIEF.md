# REPORT BRIEF — Drone Audio Denoiser (NLMS + DPDFNet AI)

> **How to use this file:** paste it to Claude with the instruction at the
> bottom ("REPORT REQUEST"). Everything Claude needs — context, numbers,
> caveats and their resolutions — is in here. No need to re-run anything.

## 1. Project summary

Capstone project: speech enhancement for audio captured on/near a drone,
where continuous quadcopter motor noise dominates. Two-stage system:

1. **Classical DSP front-end** — 2-mic NLMS adaptive cancellation (256-tap,
   μ=0.05, VAD-gated) → notch bank (1450/1550/3000 Hz propeller harmonics)
   → adaptive spectral subtraction (or Wiener) → HF restore + compression.
2. **AI post-filter** — DPDFNet (dual-path RNN, 16 kHz) fine-tuned on
   drone-noise mixtures; weights: `DFN2_finetune/dpdfnet_finetuned (1).pth`.

Delivered as a Windows desktop app (`drone_app_qt.py`, PySide6) built to
`dist/DroneAudioQt/DroneAudioQt.exe` via PyInstaller. The app captures the
live stereo feed (L = main mic, R = reference mic) from the drone's ESP32
over WiFi TCP, runs the full chain, and produces `results/`-style outputs:
stage WAVs (playable/saveable), dark-theme graphs, metrics + session logs.

## 2. System architecture

```text
ESP32 (2× INMP441, shared I2S, L=main/R=ref) ──WiFi TCP:8000──▶ app
        MAGIC-framed 16 kHz int16 stereo (512-frame packets)
  ▶ pre-emphasis ▶ VAD-gated NLMS (256-tap, μ=0.05, freezes on speech)
  ▶ notch 1450/1550/3000 Hz ▶ adaptive spec-sub (or Wiener)
  ▶ HF restore +3 dB ▶ 4:1 compression
  (Input gain dB in the app boosts quiet feeds equally on both mics with
  auto peak-limiting; firmware stays at the bit-exact >>16 shift.)
  ▶ DPDFNet finetuned .pth (torch CPU, ~real-time: 20 s audio in ~4 s)
  ▶ session folder: 5 stage WAVs + 6 PNGs + metrics.json + notes.txt
```

## 3. Canonical demo results (measured, 20 s segment)

Setup: `simulate_two_mics` on `drone_noise_1.wav` + `clean_speech_1.wav`
(seconds 10–30: 10 s drone-only warm-up then speech), speech_gain=0.6,
noise_gain 0.8/0.9, 0.5 ms ref delay, 5% speech leakage. Source:
`report_figures/demo_metrics_20s.json`.

| Stage | Seg-SNR (dB) | SI-SDR (dB) | STOI | Level (dBFS) |
|---|---|---|---|---|
| noisy (main mic) | −9.79 | −14.11 | 0.656 | −15.47 |
| + NLMS | −8.68 (+1.11) | −10.35 (+3.76) | 0.658 | −19.13 |
| + notch bank | −8.58 (+1.21) | −9.77 (+4.34) | 0.659 | −19.77 |
| + DSP post-filter (adapt. spec-sub) | −6.20 (+3.59) | −9.05 (+5.06) | 0.631 | −21.59 |
| + **finetuned AI** | **+1.14 (+10.93)** | **−0.80 (+13.31)** | **0.735** | −33.50 |

Headline deltas (noisy → final): **+10.9 dB seg-SNR, +13.3 dB SI-SDR,
STOI 0.656 → 0.735**. VAD reported 40% speech on this segment (sensible:
adapts during noise-only frames). Finetuned-AI runtime: 20 s audio in
3.6 s on CPU (test machine, no GPU).

Single-mic fallback (no ref mic → NLMS skipped, same segment):
dsp_out seg-SNR −7.83, SI-SDR −10.56, STOI 0.631 — DSP-only still helps,
AI then applies as normal.

Base (pretrained, non-finetuned) dpdfnet2 ONNX on a 4 s speech segment
(separately verified): seg-SNR −9.97 → +2.93, SI-SDR −15.42 → +7.88,
STOI 0.566 → 0.754. (Different segment from the table above — do not mix
rows; report it as a separate verification.)

Known metric behavior: STOI dips slightly at the DSP stage (0.659→0.631)
because aggressive spectral subtraction trades intelligibility for noise
floor — the AI stage more than recovers it (0.735). This matches the
repo's documented tradeoff (notching is STOI-neutral, spec-sub costs
≈0.008).

## 4. Gain staging (firmware shift + app gain knob)

The INMP441 emits 24-bit audio left-justified in each 32-bit I2S word, so
the firmware reads 32-bit stereo and shifts down to int16. Shift table,
measured through NLMS on the same 4 s demo mix:

| Shift | Gain vs correct | Main-mic clipped | NLMS seg-SNR | NLMS STOI |
|---|---|---|---|---|
| >>16 | +0 dB | 0% | −9.66 dB | 0.476 |
| >>14 | +12 dB | 18% | −10.00 (floor) | 0.481 |
| >>13 | +18 dB | 50% | −10.00 (floor) | 0.471 |
| >>11 | +30 dB | 86% | −10.00 (floor) | 0.438 |

Decision: firmware stays at **>>16** (`PCM_SHIFT` in `ESP32_FIRMWARE.ino`).
Clipping destroys the linear main/ref relationship NLMS depends on and
sprays clipping harmonics into speech bands — measured strictly worse,
never beneficial, even "only on the noise" (the shift sees the mixed
signal; speech alone at −26 dBFS still clips 29% at >>11). Speech ~30 dB
below the motors still sits ~50 dB above the 16-bit noise floor, so
nothing is lost. Photo: `report_figures/mic_gain_check.png` (clipped vs
clean waveform at the same speech level).

Boosting happens in the app instead: the **Input gain dB** field applies
equal gain to both mics (preserves NLMS balance) with auto peak-limiting
at 0.99 full scale. Verified: +6 dB in → ×1.995 RMS out; +40 dB on a hot
feed → limited, never clips; 0 dB → bit-identical path. Rule of thumb:
noisy-stage card below ~−35 dBFS → boost until −25…−15 dBFS.

## 5. Caveats — status

1. **`.pth` → `.onnx` export blocked (torch 2.13).** Tried: dynamo
   exporter (no ONNX function for `aten.mul.Scalar`); legacy exporter
   opset-17 with dynamic AND static shapes (allowzero-`Reshape` mismatch
   in the model's custom Stft/Istft path); legacy opset-14
   (`aten::stft` needs opset ≥ 17). Root cause is the DPDFNet snapshot's
   custom STFT modules vs torch 2.13 exporters — not our weights.
   **Resolution:** app runs the finetuned weights via the torch backend
   (verified above); `export_finetuned_to_onnx.py` docstring records the
   evidence. Consequence: the exe bundles CPU-torch (~730 MB Tk build,
   ~846 MB Qt build, after excluding ~580 MB of unrelated site-packages
   junk; excludes verified with a full-workload harness during
   development, see `build_exe_qt.bat`).
2. **VAD settings vs repo scripts.** The repo's VAD (threshold 1.5×,
   ZCR fallback at 0.3×) froze NLMS permanently on these clips (99.7%
   "speech" on pure drone noise → NLMS adapted never → 0 dB effect).
   **Resolution:** app uses threshold 3.0× warm-up energy + ZCR fallback
   at 0.5×, exposed in the UI as "VAD factor" (default 3.0, repo parity
   achievable by entering 1.5). Verified: 40% speech, monotonic
   stage-by-stage SNR gains.
3. **AI-backend import shadowing (found + fixed this session).**
   The torch path's `sys.path` manipulation permanently shadowed the
   pip `dpdfnet` package, breaking the base-ONNX fallback in the same
   process (`AttributeError`, silent DSP-only bypass). Fixed with
   save/restore of `sys.path` + `sys.modules`; verified torch→base
   works in one process.
4. **Base-ONNX "silence" false alarm.** Base model returned near-zero
   output on a synthetic 440 Hz tone probe — investigation showed the
   model was correctly removing a stationary non-speech tone; on real
   speech it gains +12.9 dB seg-SNR. No code change needed.

## 6. File map (what each thing is)

- `drone_app_qt.py` — Qt dashboard (dark GCS theme, header pills,
  telemetry cards, sidebar, Stages/Graphs/Metrics/Batch/Compare tabs;
  classic NLMS default, scrollable pipeline panel, QThread workers).
- `qt_theme.py` — QSS theme + status pills/cards (presentation only).
- `esp32_client.py` — WiFi TCP capture with chunked streaming (live
  waterfall), mono/stereo (loopback-tested bit-exact).
- `dsp_pipeline.py` — classic engine: VAD-gated NLMS + metrics.
- `dsp_advanced.py` — advanced engine: FBLMS + DTD + VSS + wind/DC.
- `session_tools.py` — batch folder→CSV, JSON airframe profiles, PDF.
- `ai_postfilter.py` — AI backends: finetuned-ONNX → torch `.pth` →
  base dpdfnet2 → bypass (never raises).
- `app_plots.py` — dark-theme figures.
- `ESP32_FIRMWARE.ino` — drone ESP32 sketch (dual INMP441, 32-bit I2S,
  AP + TCP stereo server).
- `DFN2_finetune/` — Modal fine-tuning pipeline + finetuned `.pth`.
- `report_figures/` — photos for the report (see Section 7) +
  `demo_metrics_20s.json` / `adv_metrics.json` (numbers behind fig06/10).
- `build_exe_qt.bat`, `setup.bat`, `requirements_qt.txt`, `README_APP.md` —
  build/install/run docs (`setup.bat` = clone-and-run installer).

## 7. Photos for the report (in `report_figures/`)

Embed these where indicated; all are referenced by the sections above:

| File | Content | Use in report section |
|---|---|---|
| fig01_time_domain.png | 5 stage waveforms, 20 s canonical segment | Results |
| fig02_fft_comparison.png | spectra before/after each stage | Results / DSP |
| fig03_spectrogram_noisy.png | noisy input spectrogram | Results |
| fig04_spectrogram_final.png | final AI output spectrogram | Results |
| fig05_vad_mask.png | VAD mask (green = speech, NLMS frozen) | DSP design |
| fig06_snr_summary.png | seg-SNR bar chart (matches Section-3 table) | Results |
| mic_gain_check.png | >>11 clipped vs >>14 clean waveform | Gain staging |
| qt_dashboard_stages.png | Qt app: header pills, cards, stage players | Application |
| qt_dashboard_graphs.png | Qt app: embedded graphs tab | Application |
| qt_dashboard_batch.png | Qt app: batch folder mode | Application |
| qt_dashboard_compare.png | Qt app: session compare | Application |
| fig07_adv_stages.png | FBLMS pipeline stage waveforms | Results (new methods) |
| fig08_dtd_masks.png | ground truth vs Geigel/coherence freeze | DSP design |
| fig09_vss_mu.png | variable step size over blocks | DSP design |
| fig10_method_compare.png | classic vs FBLMS, DSP and +AI bars | Results (new methods) |
| adv_metrics.json | exact numbers behind fig10 | Results (new methods) |

## 8. How to run / rebuild / verify

```bat
setup.bat                 :: clone-and-run install (venv + dependencies)
python drone_app_qt.py    :: run from source (Qt, classic NLMS default)
build_exe_qt.bat          :: rebuild dist\DroneAudioQt\DroneAudioQt.exe
```

Verified during development: loopback ESP32 capture bit-exact (mono +
stereo, incl. chunked streaming); full Qt GUI end-to-end 30/30 checks
(offscreen); rebuilt Qt exe launches and stays alive. Not yet verified: real ESP32 hardware on WiFi (no hardware
connected during development).

## 9. REPORT REQUEST (instruction for Claude)

Using ONLY the information in this brief (do not invent numbers, do not
re-run benchmarks), write a detailed engineering project report suitable
for a capstone submission, with these sections:

1. Executive summary (with the headline metric deltas)
2. Problem statement (drone ego-noise, why 2-mic + AI)
3. System architecture (hardware → ESP32 link → DSP → AI → outputs)
4. DSP front-end design (NLMS theory + VAD gating, notch bank, both
   post-filters, post-processing) — include the VAD-tuning finding;
   embed fig05 here
5. Gain staging (firmware >>16 decision with the Section-4 table, why
   clipping never helps, app gain knob + rule of thumb); embed
   mic_gain_check here
6. AI post-filter (DPDFNet fine-tuning data recipe from
   `DFN2_finetune/dfn_finetune.py`: LibriSpeech + DADS mixtures,
   NLMS-prefiltered inputs, SI-SDR loss; runtime backend strategy)
7. Results & evaluation (present the Section-3 table + headline deltas,
   the single-mic fallback, the base-model verification; discuss the
   STOI dip-and-recovery honestly; embed fig01–fig04 and fig06 here)
8. Application & deployment (desktop app features with the three
   dashboard screenshots, session-log format, exe packaging + size
   tradeoff from the torch bundling, 22/22 e2e verification)
9. Limitations & future work (derived strictly from Sections 5 and 8:
   ONNX-export block, exe size, live-hardware validation still pending)
10. Conclusion

Tone: technical, honest, quantitative. Flag every number with its
measurement context (20 s demo segment; separate 4 s segment for base).
Length: ~1500–2500 words plus the results table. Markdown format with
headers and tables.
