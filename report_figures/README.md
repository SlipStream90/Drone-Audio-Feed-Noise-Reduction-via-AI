# Report figures (everything Claude needs for the report)

Canonical pipeline figures (deterministic synthetic 2-mic fixture, 12 s,
known speech activity; FBLMS + Geigel + spec-sub + finetuned torch AI) —
these match `demo_metrics_20s.json`:

| File | Shows |
|---|---|
| fig01_time_domain.png | 5 stage waveforms (noisy → AI output) |
| fig02_fft_comparison.png | spectra before/after each stage |
| fig03_spectrogram_noisy.png | noisy input spectrogram |
| fig04_spectrogram_final.png | final AI output spectrogram |
| fig05_vad_mask.png | DTD freeze mask (green = speech, FBLMS frozen) |
| fig06_snr_summary.png | seg-SNR bar chart per stage |
| demo_metrics_20s.json | exact numbers behind fig06 |

Playable samples (30 s each, synthetic fixture, same chain — GitHub plays
these inline):

| File | Content |
|---|---|
| sample_noisy.wav | pre-pipeline input (speech + drone noise) |
| sample_final_ai.wav | post-pipeline AI output |

New-methods figures (deterministic synthetic 2-mic fixture with known
speech activity; absolute STOI understated on synthetic harmonic speech,
trends valid) — numbers in `adv_metrics.json`:

| File | Shows |
|---|---|
| fig07_adv_stages.png | FBLMS pipeline stage waveforms |
| fig08_dtd_masks.png | ground-truth activity vs Geigel/coherence freeze |
| fig09_vss_mu.png | variable step size over blocks (0.3 → 0.01) |
| fig10_method_compare.png | classic vs FBLMS, DSP and +AI bars |
| adv_metrics.json | exact numbers behind fig10 |

Hardware / app photos:

| File | Shows |
|---|---|
| mic_gain_check.png | firmware >>11 (clipped) vs >>14 (clean) waveform |
| qt_dashboard_stages.png | Qt app: header pills, cards, stage players |
| qt_dashboard_graphs.png | Qt app: embedded graphs tab |
| qt_dashboard_batch.png | Qt app: batch folder mode |
| qt_dashboard_compare.png | Qt app: session compare |
