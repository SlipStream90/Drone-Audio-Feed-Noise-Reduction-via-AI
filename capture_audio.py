"""Capture the drone's stereo audio feed and save raw + enhanced WAVs.

Connect the laptop to the ESP's WiFi first (DRONE_AUDIO, or the flight AP
when running the merged firmware — same network either way), then:

    python capture_audio.py --seconds 8
    python capture_audio.py --host 192.168.4.1 --seconds 12 --out hover.wav

Saves three files: <out> = unprocessed stereo capture (ch0 = MAIN mic,
ch1 = REF mic), <out>_dsp.wav = FBLMS + notch + post-filter only, and the AI
output. Default AI = reuse_after_dsp (DSP output, then NVIDIA RE-USE ->
<out>_dsp_reuse.wav). Other --ai-prefer values run on the noisy main mic:
auto = fine-tuned DPDFNet (<out>_dpdfnet.wav), clearvoice, reuse. Use --no-ai
for DSP-only or --no-enhance to keep just the raw capture.
"""

import argparse
import os
import sys
import time

import numpy as np

import dsp_advanced as A
import ai_postfilter as AI
import esp32_client
from dsp_pipeline import save_wav

HERE = os.path.dirname(os.path.abspath(__file__))
AUDIOCPP_CLI = os.path.join(HERE, "tools", "audio.cpp", "audiocpp_cli.exe")
REUSE_MODEL = os.path.join(HERE, "models", "reuse-nemotronlabs-f32.gguf")


def build_parser():
    ap = argparse.ArgumentParser(
        description="Record drone ESP32 audio; save raw + enhanced WAVs.")
    ap.add_argument("--host", default="192.168.4.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--channels", type=int, default=2, choices=(1, 2))
    ap.add_argument("--framed", action=argparse.BooleanOptionalAction,
                    default=True)
    ap.add_argument("--out", default=None,
                    help="raw capture path (default: capture_<stamp>_noisy.wav); "
                         "DSP-only goes to <same>_dsp.wav, AI-only to <same>_dpdfnet.wav")
    ap.add_argument("--dtd", default="geigel",
                    choices=("geigel", "coherence", "off"))
    ap.add_argument("--postfilter", default="specsub",
                    choices=("specsub", "wiener"))
    ap.add_argument("--no-ai", action="store_true",
                    help="skip the AI post-filter (DSP only)")
    ap.add_argument("--ai-prefer", default="reuse_after_dsp",
                    choices=("reuse_after_dsp", "auto", "reuse", "clearvoice", "torch", "finetuned_onnx",
                             "onnx_base"))
    ap.add_argument("--no-enhance", action="store_true",
                    help="save only the raw capture, skip DSP+AI")
    ap.add_argument("--reuse", action="store_true",
                    help="also run NVIDIA RE-USE (GGUF, audio.cpp CPU) "
                         "directly on the noisy capture; saves <out>_reuse.wav")
    ap.add_argument("--reuse-model", default=REUSE_MODEL)
    ap.add_argument("--reuse-chunk-sec", type=float, default=0.0,
                    help="chunk long captures (e.g. 10 with 1s overlap "
                         "auto-added); 0 = whole file at once")
    return ap


def _dbfs(x):
    return float(20 * np.log10(float(np.sqrt(np.mean(
        np.asarray(x, dtype=np.float64) ** 2))) + 1e-12))


def _run_reuse(noisy_path, out_path, model_path, chunk_sec=0.0):
    """Run RE-USE GGUF directly on the noisy file. Returns info string,
    or None if the runtime/model is missing (never raises)."""
    import subprocess
    if not os.path.isfile(AUDIOCPP_CLI):
        return None, "RE-USE skipped (tools/audio.cpp/audiocpp_cli.exe missing)"
    if not os.path.isfile(model_path):
        return None, f"RE-USE skipped (model missing: {model_path})"
    cmd = [AUDIOCPP_CLI, "--task", "s2s", "--family", "reuse",
           "--model", model_path, "--backend", "cpu",
           "--audio", noisy_path, "--out", out_path]
    if chunk_sec and chunk_sec > 0:
        cmd += ["--request-option",
                f"audio_chunk_duration_sec={chunk_sec}",
                "--request-option", "audio_chunk_overlap_sec=1"]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True,
                           timeout=max(600, int(30 * chunk_sec + 300)))
    except Exception as ex:  # noqa: BLE001 (missing binary, timeout, ...)
        return None, f"RE-USE failed: {ex}"
    if r.returncode != 0 or not os.path.isfile(out_path):
        tail = (r.stderr or r.stdout or "")[-300:].strip()
        return None, f"RE-USE failed (rc={r.returncode}): {tail}"
    return out_path, (f"RE-USE: {os.path.basename(model_path)} "
                      f"via audio.cpp (cpu{' +chunk' if chunk_sec else ''})")


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.seconds <= 0 or args.seconds > esp32_client.MAX_CAPTURE_S:
        print(f"seconds must be 1-{esp32_client.MAX_CAPTURE_S:g}", file=sys.stderr)
        return 2
    noisy_path = args.out or os.path.join(
        HERE, "capture_" + time.strftime("%Y%m%d_%H%M%S") + "_noisy.wav")
    stem, ext = os.path.splitext(noisy_path)
    dsp_path = stem + "_dsp" + (ext or ".wav")
    dpdf_path = stem + "_dpdfnet" + (ext or ".wav")

    print(f"Connecting to {args.host}:{args.port} ...")
    t0 = time.time()
    try:
        raw = esp32_client.quick_capture_stream(
            args.host, args.port, args.seconds,
            sample_rate=16000, channels=args.channels, framed=args.framed,
            chunk_seconds=0.25,
            progress_cb=lambda f: print(f"\r  capture {100*f:5.1f}%",
                                        end="", flush=True))
    except esp32_client.ESP32ConnectionError as ex:
        print(f"\nCapture failed: {ex}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nInterrupted.", file=sys.stderr)
        return 130
    print(f"\nGot {len(raw)/16000:.1f}s in {time.time()-t0:.1f}s wall time.")

    audio = esp32_client.ESP32AudioClient.int16_to_float(raw).astype(
        np.float64)
    if audio.ndim == 2:
        main, ref = audio[:, 0], audio[:, 1]
        for i, name in enumerate(("main(L)", "ref(R)")):
            print(f"  {name}: peak {_dbfs(audio[:, i]):+.1f} dBFS")
    else:
        main, ref = audio, None
        print(f"  mono: peak {_dbfs(audio):+.1f} dBFS")
    save_wav(noisy_path, audio, 16000)
    print(f"Saved raw: {noisy_path}")
    if args.no_enhance:
        return 0

    print("Running DSP front-end ...")
    res = A.run_advanced_pipeline(main, ref, fs=16000, dtd=args.dtd,
                                  postfilter=args.postfilter)
    stages = res["stages"]
    for note in res["notes"]:
        print(f"  {note}")
    save_wav(dsp_path, np.asarray(stages["dsp_out"], dtype=np.float64), 16000)
    print(f"Saved DSP only: {dsp_path}")
    final = None
    ai_info = "AI disabled (--no-ai)."
    if not args.no_ai:
        suffix = {"reuse": "_reuse", "reuse_after_dsp": "_dsp_reuse",
                  "clearvoice": "_clearvoice"}.get(args.ai_prefer, "_dpdfnet")
        dpdf_path = stem + suffix + (ext or ".wav")
        src = "DSP output" if args.ai_prefer == "reuse_after_dsp"             else "noisy main mic"
        print(f"Running AI ({args.ai_prefer}, on the {src}) ...")
        final, ai_info = AI.enhance_stages(
            {"noisy": main, "dsp_out": stages["dsp_out"]}, 16000,
            prefer=args.ai_prefer)
        save_wav(dpdf_path, np.asarray(final, dtype=np.float64), 16000)
        print(f"Saved AI output: {dpdf_path}")
    print(f"  {ai_info}")
    items = list(stages.items())
    if final is not None:
        items.append(("ai_only", final))
    print("  levels dBFS: " + ", ".join(
        f"{k}={_dbfs(v):+.1f}" for k, v in items))
    return 0


if __name__ == "__main__":
    sys.exit(main())
