# Report assets (photos for the Claude report)

Canonical pipeline figures (20 s demo segment, seconds 10-30 of
`drone_noise_1.wav` + `clean_speech_1.wav`, stereo 2-mic mix,
specsub + finetuned torch AI) - these match `demo_metrics_20s.json`
and the numbers in REPORT_BRIEF.md Section 3:

| File | Shows |
|---|---|
| fig01_time_domain.png | 5 stage waveforms (noisy -> AI output) |
| fig02_fft_comparison.png | spectra before/after each stage |
| fig03_spectrogram_noisy.png | noisy input spectrogram |
| fig04_spectrogram_final.png | final AI output spectrogram |
| fig05_vad_mask.png | VAD mask (green = speech, NLMS frozen) |
| fig06_snr_summary.png | seg-SNR bar chart per stage |
| demo_metrics_20s.json | exact numbers behind fig06 |

Dashboard screenshots (real app, 4 s stereo WiFi capture, full run):

| File | Shows |
|---|---|
| app_dashboard_stages.png | header pills, telemetry cards, stage
players |
| app_dashboard_graphs.png | embedded graphs tab |
| app_dashboard_metrics.png | metrics + session log tab |
