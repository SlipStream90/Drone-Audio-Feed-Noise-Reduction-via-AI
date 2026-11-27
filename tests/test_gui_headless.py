"""Headless GUI test (no drone needed). Run from the project folder with a
Python that has PySide6 + torch (e.g. .venv_cv):

    set QT_QPA_PLATFORM=offscreen
    .venv_cv\\Scripts\\python.exe tests\\test_gui_headless.py [capture.wav]

Checks: (1) Load WAV on a stereo drone capture splits main/ref, (2) RUN
PIPELINE saves noisy / dsp_out / ai_out WAVs and the AI step really used the
fine-tuned DPDFNet weights (not the base model / bypass), (3) a simulated
live capture saves the raw stereo WAV and auto-runs the pipeline.
"""
import glob
import os
import sys
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)

import numpy as np  # noqa: E402
from PySide6 import QtCore, QtWidgets  # noqa: E402

import drone_app_qt as D  # noqa: E402
import esp32_client  # noqa: E402
import qt_theme  # noqa: E402

CAPTURE = (sys.argv[1] if len(sys.argv) > 1 else
           (sorted(glob.glob(os.path.join(HERE, "capture_*_noisy.wav")))
            or [None])[-1])
FAILS = []


def check(name, cond, extra=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  [{extra}]" if extra else ""))
    if not cond:
        FAILS.append(name)


def pump(cond, timeout):
    loop_end = time.time() + timeout
    while time.time() < loop_end:
        QtWidgets.QApplication.processEvents()
        if cond():
            return True
        time.sleep(0.05)
    return False


def main():
    assert CAPTURE and os.path.isfile(CAPTURE), "no capture wav found"
    print("capture:", CAPTURE)
    app = QtWidgets.QApplication([])
    qt_theme.apply_theme(app)
    # never block on modal dialogs
    for fn in ("information", "warning", "critical"):
        setattr(QtWidgets.QMessageBox, fn, staticmethod(lambda *a, **k: 0))
    QtWidgets.QFileDialog.getOpenFileName = staticmethod(
        lambda *a, **k: (CAPTURE, ""))
    win = App = D.App()
    win.show()

    # ---- 0. factory defaults reproduce the demo samples
    check("default AI backend is DSP then RE-USE",
          win.cb_ai.currentText() == "reuse_after_dsp")
    o = win.collect_opts()
    check("default notch Q matches the sample chain",
          tuple(o["notch_qs"]) == (30, 30, 40))

    # ---- 1. Load WAV (stereo -> main + ref)
    win.on_load_wav()
    ok = pump(lambda: win.main is not None, 30)
    check("load wav finished", ok)
    check("stereo split into main+ref",
          win.ref is not None and len(win.ref) == len(win.main),
          win.source_desc)
    check("main/ref differ (not duplicated mono)",
          win.ref is not None and not np.allclose(win.main, win.ref))

    # ---- 2. Run pipeline
    win.v_ai.setChecked(True)
    win.cb_ai.setCurrentText("auto")
    win.results = None
    t0 = time.time()
    win.on_run()
    ok = pump(lambda: win.results is not None, 600)
    check("pipeline finished", ok, f"{time.time() - t0:.0f}s")
    if win.results is not None:
        res = win.results
        files = win.stage_files
        for k in ("noisy", "dsp_out", "ai_out"):
            check(f"output saved: {k}", k in files and os.path.isfile(files[k]))
        info = res["ai_info"]
        print("ai_info:", info)
        check("AI used fine-tuned DPDFNet weights",
              "finetuned" in info and "bypass" not in info.lower())
        check("no RE-USE/ClearVoice in default run",
              "reuse_out" not in files and "RE-USE" not in info)
        y = np.asarray(res["stages"]["ai_out"])
        n = np.asarray(res["stages"]["noisy"])
        check("ai_out differs from noisy", not np.allclose(y[:len(n)], n[:len(y)]))

    # ---- 2b. DSP then RE-USE option
    pump(lambda: not win._busy(), 30)
    win.cb_ai.setCurrentText("reuse_after_dsp")
    win.results = None
    t0 = time.time()
    win.on_run()
    ok = pump(lambda: win.results is not None, 600)
    check("DSP-then-RE-USE pipeline finished", ok, f"{time.time() - t0:.0f}s")
    if win.results is not None:
        info = win.results["ai_info"]
        print("ai_info:", info)
        check("RE-USE ran on the DSP output",
              "RE-USE" in info and "DSP output" in info and "bypassed" not in info)
        st = win.results["stages"]
        check("RE-USE output differs from the DSP output",
              not np.allclose(np.asarray(st["ai_out"])[:len(st["dsp_out"])],
                              np.asarray(st["dsp_out"])[:len(st["ai_out"])]))
        check("stage label says DSP then RE-USE",
              win.stage_names["ai_out"].text() == "5. DSP then RE-USE")
    win.cb_ai.setCurrentText("auto")

    # ---- 3. simulated live capture (fake ESP32 stream)
    rng = np.random.default_rng(0)
    fake = (rng.standard_normal((16000 * 3, 2)) * 3000).astype(np.int16)
    esp32_client.quick_capture_stream = (
        lambda host, port, secs, **kw: fake)
    pump(lambda: not win._busy(), 30)  # previous worker thread fully done
    win.main = None
    win.results = None
    win.e_secs.setText("3")
    win.v_autorun.setChecked(True)
    before = set(glob.glob(os.path.join(D.RESULTS_ROOT, "captures", "*.wav")))
    win.on_capture()
    pump(lambda: win.main is not None, 30)
    after = set(glob.glob(os.path.join(D.RESULTS_ROOT, "captures", "*.wav")))
    new = sorted(after - before)
    check("raw capture auto-saved", len(new) == 1, new[-1] if new else "")
    if new:
        from scipy.io import wavfile
        fs, d = wavfile.read(new[0])
        check("saved capture is stereo 16 kHz",
              d.ndim == 2 and d.shape[1] == 2 and fs == 16000)
    ok = pump(lambda: win.results is not None, 600)
    check("auto-run pipeline fired after capture", ok)
    win.close()
    print("\nRESULT:", "ALL PASS" if not FAILS else f"{len(FAILS)} FAILED: {FAILS}")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
