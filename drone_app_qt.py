"""Drone Audio GCS - Qt edition (PySide6, PyInstaller-ready .exe).

Same chain as the Tkinter app, plus: frequency-block NLMS engine,
Geigel/coherence double-talk detection, variable step size, wind-gust
handling, batch folder mode, session compare, JSON airframe presets,
auto PDF reports, and a live waterfall during capture.

Run :  python drone_app_qt.py
Build:  build_exe_qt.bat
"""

import json
import os
import shutil
import sys
import time

# windowed (no-console) exe: stdout/stderr are None, which breaks libraries
# that print or draw progress bars (ClearVoice/tqdm). Give them a sink.
for _n in ("stdout", "stderr"):
    if getattr(sys, _n) is None:
        setattr(sys, _n, open(os.devnull, "w", encoding="utf8"))

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

import esp32_client
import dsp_pipeline
import dsp_advanced
import ai_postfilter
import app_plots
import session_tools
import qt_theme

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt, Signal, Slot
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg

try:
    from PySide6.QtMultimedia import QMediaPlayer, QAudioOutput
    HAVE_QT_AUDIO = True
except ImportError:
    HAVE_QT_AUDIO = False

RESULTS_ROOT = os.path.join(HERE, "results_live")
AI_LABELS = {"auto": "5. DPDFNet only (on noisy)",
             "torch": "5. DPDFNet only (on noisy)",
             "finetuned_onnx": "5. DPDFNet only (on noisy)",
             "onnx_base": "5. DPDFNet base only (on noisy)",
             "clearvoice": "5. ClearVoice only (on noisy)",
             "reuse": "5. RE-USE only (on noisy)",
             "reuse_after_dsp": "5. DSP then RE-USE"}
STAGE_LABELS = [("noisy", "1. Noisy input (L main)"),
                ("nlms", "2. After adaptive filter"),
                ("notched", "3. After notch bank"),
                ("dsp_out", "4. After DSP post-filter"),
                ("ai_out", "5. DPDFNet only (on noisy)")]


class Worker(QtCore.QObject):
    status = Signal(str)
    progress = Signal(float)
    chunk = Signal(object)
    done = Signal(object)
    error = Signal(str)

    def __init__(self, fn):
        super().__init__()
        self._fn = fn

    @Slot()
    def run(self):
        try:
            self._fn(self)
        except Exception as ex:  # noqa: BLE001
            import traceback
            traceback.print_exc()
            self.error.emit(str(ex))


def _rms_db(sig):
    return float(20 * np.log10(float(np.sqrt(np.mean(
        np.asarray(sig) ** 2))) + 1e-12))


class TelemCard(QtWidgets.QFrame):
    def __init__(self, key, unit=""):
        super().__init__()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        k = QtWidgets.QLabel(key)
        k.setObjectName("CardKey")
        self.val = QtWidgets.QLabel("--")
        self.val.setObjectName("CardVal")
        lay.addWidget(k)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.val)
        if unit:
            u = QtWidgets.QLabel(unit)
            u.setObjectName("Muted")
            row.addWidget(u, alignment=Qt.AlignBottom)
        row.addStretch(1)
        lay.addLayout(row)

    def set(self, v):
        self.val.setText(v)


class App(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Drone Audio GCS - NLMS + AI Denoiser")
        self.resize(1320, 860)
        self.setMinimumSize(1100, 700)

        self.fs = dsp_pipeline.FS
        self.main = self.ref = self.clean_ref = None
        self.source_desc = "no input yet"
        self.results = None
        self.session_dir = None
        self.stage_files = {}
        self._thread = None
        self._player = None

        root = QtWidgets.QWidget()
        root.setObjectName("AppRoot")
        self.setCentralWidget(root)
        outer = QtWidgets.QVBoxLayout(root)
        outer.setContentsMargins(10, 10, 10, 6)
        self._build_header(outer)

        body = QtWidgets.QHBoxLayout()
        outer.addLayout(body, 1)
        side = QtWidgets.QWidget()
        side.setFixedWidth(310)
        self._build_sidebar(QtWidgets.QVBoxLayout(side))
        body.addWidget(side)
        main = QtWidgets.QVBoxLayout()
        body.addLayout(main, 1)
        self._build_cards(main)
        self.tabs = QtWidgets.QTabWidget()
        main.addWidget(self.tabs, 1)
        self._build_stages_tab()
        self._build_graphs_tab()
        self._build_metrics_tab()
        self._build_batch_tab()
        self._build_compare_tab()

        self.statusbar = self.statusBar()
        self.statusbar.showMessage("Ready. Connect to ESP32 or load audio.")
        self._clock = QtCore.QTimer(self)
        self._clock.timeout.connect(
            lambda: self.clock_lbl.setText(time.strftime("%H:%M:%S")))
        self._clock.start(1000)

        # live waterfall state
        self._wf_buf = np.zeros(8 * self.fs)
        self._wf_img = None

        # audio playback
        if HAVE_QT_AUDIO:
            self._player = QMediaPlayer(self)
            self._audio_out = QAudioOutput(self)
            self._player.setAudioOutput(self._audio_out)

    # -- construction ------------------------------------------------------
    def _build_header(self, outer):
        bar = QtWidgets.QFrame()
        bar.setStyleSheet(f"background: {qt_theme.PANEL}; border-radius: 8px;")
        lay = QtWidgets.QHBoxLayout(bar)
        title = QtWidgets.QVBoxLayout()
        t = QtWidgets.QLabel("\u25e2 DRONE AUDIO GCS")
        t.setObjectName("Title")
        s = QtWidgets.QLabel("ESP32 stereo feed  \u2022  FBLMS/NLMS + DPDFNet AI")
        s.setObjectName("Muted")
        title.addWidget(t)
        title.addWidget(s)
        lay.addLayout(title)
        lay.addStretch(1)
        self.pill_link = QtWidgets.QLabel()
        self.pill_input = QtWidgets.QLabel()
        self.pill_ai = QtWidgets.QLabel()
        self.ind_link = qt_theme.StatusPill(self.pill_link, "LINK DOWN", "off")
        self.ind_input = qt_theme.StatusPill(self.pill_input, "NO INPUT", "off")
        self.ind_ai = qt_theme.StatusPill(self.pill_ai, "AI IDLE", "off")
        for w in (self.pill_link, self.pill_input, self.pill_ai):
            lay.addWidget(w)
        self.clock_lbl = QtWidgets.QLabel("--:--:--")
        self.clock_lbl.setObjectName("Muted")
        lay.addWidget(self.clock_lbl)
        outer.addWidget(bar)

    def _section(self, parent_lay, title):
        box = QtWidgets.QGroupBox("  " + title.upper() + "  ")
        lay = QtWidgets.QVBoxLayout(box)
        parent_lay.addWidget(box)
        return lay

    def _scroll_section(self, parent_lay, title, max_h=300):
        """Section whose content scrolls (for option-heavy blocks)."""
        box = QtWidgets.QGroupBox("  " + title.upper() + "  ")
        lay = QtWidgets.QVBoxLayout(box)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setMaximumHeight(max_h)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        inner = QtWidgets.QWidget()
        inner_lay = QtWidgets.QVBoxLayout(inner)
        inner_lay.setContentsMargins(0, 0, 6, 0)
        scroll.setWidget(inner)
        lay.addWidget(scroll)
        parent_lay.addWidget(box)
        return inner_lay

    def _row(self, parent, label, widget):
        row = QtWidgets.QHBoxLayout()
        lab = QtWidgets.QLabel(label)
        lab.setMinimumWidth(96)
        row.addWidget(lab)
        row.addWidget(widget, 1)
        parent.addLayout(row)
        return widget

    def _build_sidebar(self, side):
        f1 = self._section(side, "Link / Capture")
        self.e_host = QtWidgets.QLineEdit("192.168.4.1")
        self._row(f1, "ESP32 IP", self.e_host)
        self.e_port = QtWidgets.QLineEdit("8000")
        self._row(f1, "Port", self.e_port)
        self.cb_ch = QtWidgets.QComboBox()
        self.cb_ch.addItems(["Stereo (main+ref)", "Mono"])
        self._row(f1, "Channels", self.cb_ch)
        self.e_secs = QtWidgets.QLineEdit("8")
        self._row(f1, "Seconds", self.e_secs)
        self.v_framed = QtWidgets.QCheckBox("Framed stream (MAGIC header)")
        self.v_framed.setChecked(True)
        f1.addWidget(self.v_framed)
        self.v_autorun = QtWidgets.QCheckBox(
            "Auto-run pipeline after capture")
        self.v_autorun.setChecked(True)
        f1.addWidget(self.v_autorun)
        b = QtWidgets.QHBoxLayout()
        b_test = QtWidgets.QPushButton("Test link")
        b_test.clicked.connect(self.on_test)
        b_cap = QtWidgets.QPushButton("Capture live")
        b_cap.clicked.connect(self.on_capture)
        b.addWidget(b_test)
        b.addWidget(b_cap)
        f1.addLayout(b)

        f2 = self._section(side, "Input")
        b2 = QtWidgets.QHBoxLayout()
        b_load = QtWidgets.QPushButton("Load WAV...")
        b_load.clicked.connect(self.on_load_wav)
        b_demo = QtWidgets.QPushButton("Demo 2-mic")
        b_demo.clicked.connect(self.on_demo)
        b2.addWidget(b_load)
        b2.addWidget(b_demo)
        f2.addLayout(b2)
        self.v_input = QtWidgets.QLabel("input: none")
        self.v_input.setObjectName("Muted")
        self.v_input.setWordWrap(True)
        f2.addWidget(self.v_input)

        f3 = self._section(side, "Airframe profile")
        prow = QtWidgets.QHBoxLayout()
        self.cb_preset = QtWidgets.QComboBox()
        self.cb_preset.addItem("(default)")
        self.cb_preset.addItems(session_tools.list_presets())
        self.cb_preset.currentTextChanged.connect(self.on_preset_select)
        b_ps = QtWidgets.QPushButton("Save")
        b_ps.clicked.connect(self.on_preset_save)
        b_pd = QtWidgets.QPushButton("Del")
        b_pd.clicked.connect(self.on_preset_delete)
        prow.addWidget(self.cb_preset, 1)
        prow.addWidget(b_ps)
        prow.addWidget(b_pd)
        f3.addLayout(prow)

        f4 = self._scroll_section(side, "Pipeline", 300)
        self.sp_taps = QtWidgets.QSpinBox()
        self.sp_taps.setRange(64, 4096)
        self.sp_taps.setValue(1024)
        self._row(f4, "Taps (FBLMS)", self.sp_taps)
        self.sp_block = QtWidgets.QSpinBox()
        self.sp_block.setRange(128, 1024)
        self.sp_block.setValue(256)
        self._row(f4, "Block", self.sp_block)
        self.sp_mumin = QtWidgets.QDoubleSpinBox()
        self.sp_mumin.setRange(0.001, 0.5)
        self.sp_mumin.setSingleStep(0.005)
        self.sp_mumin.setValue(0.01)
        self._row(f4, "mu min (VSS)", self.sp_mumin)
        self.sp_mumax = QtWidgets.QDoubleSpinBox()
        self.sp_mumax.setRange(0.05, 1.0)
        self.sp_mumax.setSingleStep(0.05)
        self.sp_mumax.setValue(0.3)
        self._row(f4, "mu max (VSS)", self.sp_mumax)
        self.v_vss = QtWidgets.QCheckBox("Variable step size")
        self.v_vss.setChecked(True)
        f4.addWidget(self.v_vss)
        self.v_nlms = QtWidgets.QCheckBox("Adaptive filter (needs ref mic)")
        self.v_nlms.setChecked(True)
        f4.addWidget(self.v_nlms)
        self.cb_dtd = QtWidgets.QComboBox()
        self.cb_dtd.addItems(["geigel", "coherence", "off"])
        self.cb_dtd.currentTextChanged.connect(self._on_dtd_change)
        self._row(f4, "Double-talk", self.cb_dtd)
        self.sp_dtd = QtWidgets.QDoubleSpinBox()
        self.sp_dtd.setRange(0.1, 10.0)
        self.sp_dtd.setSingleStep(0.1)
        self.sp_dtd.setValue(2.0)
        self._row(f4, "DTD margin", self.sp_dtd)
        self.v_wind = QtWidgets.QCheckBox("Wind-gust freeze")
        self.v_wind.setChecked(True)
        f4.addWidget(self.v_wind)
        self.sp_wind = QtWidgets.QDoubleSpinBox()
        self.sp_wind.setRange(0.5, 0.99)
        self.sp_wind.setSingleStep(0.01)
        self.sp_wind.setValue(0.93)
        self._row(f4, "Gust ratio", self.sp_wind)
        self.e_notch = QtWidgets.QLineEdit("1450,1550,3000")
        self._row(f4, "Notch Hz", self.e_notch)
        self.cb_post = QtWidgets.QComboBox()
        self.cb_post.addItems(["specsub", "wiener"])
        self._row(f4, "Post-filter", self.cb_post)
        self.sp_gain = QtWidgets.QDoubleSpinBox()
        self.sp_gain.setRange(-40.0, 40.0)
        self.sp_gain.setValue(0.0)
        self._row(f4, "Input gain dB", self.sp_gain)
        self.v_ai = QtWidgets.QCheckBox("AI stage (backend below)")
        self.v_ai.setChecked(True)
        f4.addWidget(self.v_ai)
        self.cb_ai = QtWidgets.QComboBox()
        self.cb_ai.addItems(["auto", "torch", "finetuned_onnx", "onnx_base", "clearvoice", "reuse",
                             "reuse_after_dsp"])
        self.cb_ai.setCurrentText(session_tools.default_opts()["ai_prefer"])
        self.cb_ai.setToolTip("auto/torch/onnx = DPDFNet on the noisy main mic; "
                              "reuse_after_dsp = DSP output, then NVIDIA RE-USE")
        self._row(f4, "AI backend", self.cb_ai)

        f5 = self._section(side, "Actions")
        self.b_run = QtWidgets.QPushButton("\u25b6  RUN PIPELINE")
        self.b_run.setObjectName("Accent")
        self.b_run.clicked.connect(self.on_run)
        f5.addWidget(self.b_run)
        self.prog = QtWidgets.QProgressBar()
        self.prog.setRange(0, 100)
        f5.addWidget(self.prog)
        side.addStretch(1)

    def _on_dtd_change(self, text):
        self.sp_dtd.setValue(0.8 if text == "coherence" else 2.0)

    def _build_cards(self, main):
        row = QtWidgets.QHBoxLayout()
        main.addLayout(row)
        self.card_reduction = TelemCard("NOISE REDUCTION", "dB")
        self.card_segsnr = TelemCard("FINAL SEG-SNR", "dB")
        self.card_stoi = TelemCard("FINAL STOI")
        self.card_session = TelemCard("SESSION")
        for c in (self.card_reduction, self.card_segsnr, self.card_stoi,
                  self.card_session):
            row.addWidget(c)

    def _build_stages_tab(self):
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)
        # live panel
        live = QtWidgets.QGroupBox("  LIVE INPUT  ")
        ll = QtWidgets.QHBoxLayout(live)
        self.live_lvl = QtWidgets.QProgressBar()
        self.live_lvl.setRange(-60, 0)
        self.live_lvl.setValue(-60)
        self.live_lvl.setFormat("peak %v dBFS")
        self.live_lvl.setMinimumWidth(140)
        ll.addWidget(self.live_lvl)
        from matplotlib.figure import Figure
        self.wf_fig = Figure(figsize=(4, 1.4), dpi=80)
        self.wf_fig.patch.set_facecolor(qt_theme.BG)
        self.wf_ax = self.wf_fig.subplots(1, 1)
        self.wf_ax.set_facecolor("#161b22")
        self.wf_ax.set_ylim(0, 4000)
        self.wf_ax.set_xlabel("s")
        self.wf_ax.tick_params(labelsize=6, colors=qt_theme.MUTED)
        self.wf_canvas = FigureCanvasQTAgg(self.wf_fig)
        self.wf_canvas.setMinimumHeight(110)
        ll.addWidget(self.wf_canvas, 1)
        lay.addWidget(live)
        # stage rows
        top = QtWidgets.QHBoxLayout()
        hint = QtWidgets.QLabel("Pipeline stages — play or save each as WAV.")
        hint.setObjectName("Muted")
        top.addWidget(hint)
        top.addStretch(1)
        b_stop = QtWidgets.QPushButton("\u25a0  Stop playback")
        b_stop.setObjectName("Danger")
        b_stop.clicked.connect(self.on_stop)
        top.addWidget(b_stop)
        lay.addLayout(top)
        self.stage_rows = {}
        self.stage_levels = {}
        self.stage_names = {}
        for key, label in STAGE_LABELS:
            card = QtWidgets.QFrame()
            card.setStyleSheet(f"background: {qt_theme.CARD}; "
                               f"border-radius: 6px;")
            row = QtWidgets.QHBoxLayout(card)
            lab = QtWidgets.QLabel(label)
            lab.setMinimumWidth(240)
            row.addWidget(lab)
            self.stage_names[key] = lab
            lvl = QtWidgets.QLabel("-- dBFS")
            lvl.setObjectName("Muted")
            lvl.setMinimumWidth(90)
            row.addWidget(lvl)
            self.stage_levels[key] = lvl
            row.addStretch(1)
            bp = QtWidgets.QPushButton("\u25b6  Play")
            bp.clicked.connect(lambda _=False, k=key: self.on_play(k))
            bs = QtWidgets.QPushButton("Save as...")
            bs.clicked.connect(lambda _=False, k=key: self.on_save_stage(k))
            row.addWidget(bp)
            row.addWidget(bs)
            lay.addWidget(card)
            self.stage_rows[key] = (bp, bs)
            self._set_row_state(key, False)
        lay.addStretch(1)
        self.tabs.addTab(tab, "  Audio stages  ")

    def _build_graphs_tab(self):
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QtWidgets.QWidget()
        self.graphs_lay = QtWidgets.QVBoxLayout(inner)
        scroll.setWidget(inner)
        lay.addWidget(scroll)
        self.tabs.addTab(tab, "  Graphs  ")

    def _build_metrics_tab(self):
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)
        self.txt = QtWidgets.QTextEdit()
        self.txt.setReadOnly(True)
        lay.addWidget(self.txt, 1)
        row = QtWidgets.QHBoxLayout()
        b_open = QtWidgets.QPushButton("Open session folder")
        b_open.clicked.connect(self.on_open_folder)
        b_pdf = QtWidgets.QPushButton("Export PDF report")
        b_pdf.clicked.connect(self.on_export_pdf)
        row.addWidget(b_open)
        row.addWidget(b_pdf)
        row.addStretch(1)
        lay.addLayout(row)
        self.tabs.addTab(tab, "  Metrics & log  ")

    def _build_batch_tab(self):
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)
        row = QtWidgets.QHBoxLayout()
        self.b_in = QtWidgets.QLabel("(input folder)")
        self.b_in.setObjectName("Muted")
        b_pick_in = QtWidgets.QPushButton("Input folder...")
        b_pick_in.clicked.connect(self._pick_batch_in)
        self.b_out = QtWidgets.QLabel("(output folder)")
        self.b_out.setObjectName("Muted")
        b_pick_out = QtWidgets.QPushButton("Output folder...")
        b_pick_out.clicked.connect(self._pick_batch_out)
        row.addWidget(b_pick_in)
        row.addWidget(self.b_in, 1)
        row.addWidget(b_pick_out)
        row.addWidget(self.b_out, 1)
        lay.addLayout(row)
        hint = QtWidgets.QLabel(
            "Stereo WAV = main+ref 2-mic, mono = single-mic. "
            "A clean/ subfolder with same-named files enables full metrics. "
            "Uses the current sidebar options + airframe profile.")
        hint.setObjectName("Muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        row2 = QtWidgets.QHBoxLayout()
        b_run = QtWidgets.QPushButton("\u25b6  RUN BATCH")
        b_run.setObjectName("Accent")
        b_run.clicked.connect(self.on_batch)
        self.batch_prog = QtWidgets.QProgressBar()
        self.batch_prog.setRange(0, 100)
        row2.addWidget(b_run)
        row2.addWidget(self.batch_prog, 1)
        lay.addLayout(row2)
        self.batch_table = QtWidgets.QTableWidget(0, 6)
        self.batch_table.setHorizontalHeaderLabels(
            ["file", "mode", "in dBFS", "out dBFS", "reduction", "segSNR"])
        self.batch_table.horizontalHeader().setStretchLastSection(True)
        self.batch_table.setAlternatingRowColors(True)
        lay.addWidget(self.batch_table, 1)
        row3 = QtWidgets.QHBoxLayout()
        b_csv = QtWidgets.QPushButton("Open metrics.csv")
        b_csv.clicked.connect(self._open_batch_csv)
        row3.addWidget(b_csv)
        row3.addStretch(1)
        lay.addLayout(row3)
        self._batch_in = self._batch_out = None
        self._batch_csv = None
        self.tabs.addTab(tab, "  Batch  ")

    def _build_compare_tab(self):
        tab = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(tab)
        row = QtWidgets.QHBoxLayout()
        self.c_a = QtWidgets.QLabel("(session A)")
        self.c_a.setObjectName("Muted")
        b_a = QtWidgets.QPushButton("Session A...")
        b_a.clicked.connect(lambda: self._pick_session("A"))
        self.c_b = QtWidgets.QLabel("(session B)")
        self.c_b.setObjectName("Muted")
        b_b = QtWidgets.QPushButton("Session B...")
        b_b.clicked.connect(lambda: self._pick_session("B"))
        row.addWidget(b_a)
        row.addWidget(self.c_a, 1)
        row.addWidget(b_b)
        row.addWidget(self.c_b, 1)
        lay.addLayout(row)
        self.cmp_table = QtWidgets.QTableWidget(0, 4)
        self.cmp_table.setHorizontalHeaderLabels(["metric", "A", "B", "Δ (B−A)"])
        self.cmp_table.horizontalHeader().setStretchLastSection(True)
        self.cmp_table.setAlternatingRowColors(True)
        lay.addWidget(self.cmp_table, 1)
        self.cmp_params = QtWidgets.QTextEdit()
        self.cmp_params.setReadOnly(True)
        self.cmp_params.setMaximumHeight(150)
        lay.addWidget(self.cmp_params)
        self._sess_a = self._sess_b = None
        self.tabs.addTab(tab, "  Compare  ")

    # -- worker plumbing -----------------------------------------------------
    def _busy(self):
        return self._thread is not None and self._thread.isRunning()

    def _start_worker(self, fn, on_done, progress_sink=None):
        if self._busy():
            QtWidgets.QMessageBox.warning(self, "Busy",
                                          "A task is already running.")
            return False
        self._thread = QtCore.QThread(self)
        self._worker = Worker(fn)
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.status.connect(self.statusbar.showMessage)
        sink = progress_sink if progress_sink is not None else self.prog
        # queued onto the GUI thread via a Slot (a lambda would run
        # setValue() in the worker thread -> unsafe, can crash)
        self._progress_sink = sink
        self._worker.progress.connect(self._on_progress)
        self._worker.chunk.connect(self.on_live_chunk)
        # completion callbacks always run on the GUI thread (plain closures
        # would otherwise execute in the worker thread and touch widgets)
        self._done_cb = on_done
        self._worker.done.connect(self._dispatch_done)
        self._worker.done.connect(lambda _, t=self._thread: t.quit())
        self._worker.error.connect(self._on_error)
        self._worker.error.connect(lambda _, t=self._thread: t.quit())
        self._thread.finished.connect(self._worker.deleteLater)
        self._thread.finished.connect(self._thread.deleteLater)
        self._thread.finished.connect(self._on_worker_gone)
        self._thread.start()
        return True

    @Slot(object)
    def _dispatch_done(self, payload):
        cb = getattr(self, "_done_cb", None)
        if cb is not None:
            cb(payload)

    @Slot(float)
    def _on_progress(self, f):
        sink = getattr(self, "_progress_sink", None) or self.prog
        sink.setValue(int(max(0.0, min(1.0, f)) * 100))

    @Slot()
    def _on_worker_gone(self):
        self._thread = None
        self._worker = None

    @Slot(str)
    def _on_error(self, msg):
        self.prog.setValue(0)
        self.statusbar.showMessage("Error: " + msg)
        self.ind_link.set("LINK FAIL", "err")
        QtWidgets.QMessageBox.critical(self, "Error", msg)

    # -- options ---------------------------------------------------------------
    def collect_opts(self):
        notch = session_tools._parse_notch_freqs(self.e_notch.text())
        return session_tools.clean_opts({
            "use_nlms": self.v_nlms.isChecked(),
            "taps": self.sp_taps.value(), "block": self.sp_block.value(),
            "mu_min": self.sp_mumin.value(), "mu_max": self.sp_mumax.value(),
            "vss": self.v_vss.isChecked(),
            "dtd": self.cb_dtd.currentText(),
            "dtd_thresh": self.sp_dtd.value(),
            "wind_freeze": self.v_wind.isChecked(),
            "wind_ratio": self.sp_wind.value(),
            "notch_freqs": list(notch),
            "postfilter": self.cb_post.currentText(),
            "input_gain_db": self.sp_gain.value(),
            "use_ai": self.v_ai.isChecked(),
            "ai_prefer": self.cb_ai.currentText(),
        })

    def apply_opts(self, o):
        o = session_tools.clean_opts(o)
        self.sp_taps.setValue(o["taps"])
        self.sp_block.setValue(o["block"])
        self.sp_mumin.setValue(o["mu_min"])
        self.sp_mumax.setValue(o["mu_max"])
        self.v_vss.setChecked(o["vss"])
        self.v_nlms.setChecked(o["use_nlms"])
        self.cb_dtd.setCurrentText(o["dtd"])
        self.v_wind.setChecked(o["wind_freeze"])
        self.sp_wind.setValue(o["wind_ratio"])
        self.e_notch.setText(",".join(str(int(f)) for f in o["notch_freqs"]))
        self.cb_post.setCurrentText(o["postfilter"])
        self.sp_gain.setValue(o["input_gain_db"])
        self.v_ai.setChecked(o["use_ai"])
        self.cb_ai.setCurrentText(o["ai_prefer"])

    # -- link / capture / input --------------------------------------------------
    def on_test(self):
        if self._busy():
            return
        host = self.e_host.text().strip()
        try:
            port = int(self.e_port.text().strip())
        except ValueError:
            QtWidgets.QMessageBox.critical(self, "Input",
                                           "Port must be a number.")
            return
        if not host:
            QtWidgets.QMessageBox.critical(self, "Input",
                                           "ESP32 host is empty.")
            return
        self.statusbar.showMessage(f"Testing {host}:{port} ...")
        self.ind_link.set("LINK ...", "warn")

        def fn(w):
            try:
                c = esp32_client.ESP32AudioClient(host, port)
                c.test_connection()
                w.status.emit(f"Link OK: {host}:{port} reachable.")
            except Exception as ex:  # noqa: BLE001
                w.error.emit(f"Cannot reach ESP32 at {host}:{port}: {ex}")
                return
            w.done.emit({"ok": True})

        def on_done(_):
            self.ind_link.set("LINK OK", "ok")

        self._start_worker(fn, on_done)

    def on_capture(self):
        try:
            secs = float(self.e_secs.text())
            port = int(self.e_port.text().strip())
            assert secs > 0
            assert 1 <= port <= 65535
            secs = min(secs, esp32_client.MAX_CAPTURE_S)
        except (ValueError, AssertionError):
            QtWidgets.QMessageBox.critical(self, "Input",
                                           "Seconds must be 1-300, "
                                           "port 1-65535.")
            return
        host = self.e_host.text().strip()
        stereo = self.cb_ch.currentText().startswith("Stereo")
        framed = self.v_framed.isChecked()
        self.prog.setValue(0)
        self._wf_buf = np.zeros(8 * self.fs)
        self.ind_link.set("CAPTURING", "warn")
        self.statusbar.showMessage(f"Capturing {secs:.0f}s from {host}:{port} ...")
        acc = []

        def fn(w):
            raw = esp32_client.quick_capture_stream(
                host, port, secs, sample_rate=self.fs,
                channels=2 if stereo else 1, framed=framed,
                chunk_seconds=0.25,
                on_chunk=lambda a: (acc.append(a), w.chunk.emit(a)),
                progress_cb=lambda f: w.progress.emit(f * 0.99))
            w.progress.emit(1.0)
            if raw.ndim == 2:
                main = esp32_client.ESP32AudioClient.int16_to_float(
                    raw[:, 0]).astype(np.float64)
                ref = esp32_client.ESP32AudioClient.int16_to_float(
                    raw[:, 1]).astype(np.float64)
                desc = (f"ESP32 stereo {len(main)/self.fs:.1f}s "
                        f"(L main + R ref) @ {host}")
            else:
                main = esp32_client.ESP32AudioClient.int16_to_float(
                    raw).astype(np.float64)
                ref, desc = None, f"ESP32 mono {len(main)/self.fs:.1f}s @ {host}"
            w.done.emit({"main": main, "ref": ref, "desc": desc})

        def on_done(res):
            self.main, self.ref = res["main"], res["ref"]
            self.clean_ref = None
            self.source_desc = res["desc"]
            self.v_input.setText("input: " + res["desc"])
            self.ind_link.set("LINK OK", "ok")
            self.ind_input.set("INPUT READY", "info")
            # like capture_audio.py: the raw capture is written to disk
            # immediately (never lost even if the pipeline is not run)
            saved = ""
            try:
                cdir = os.path.join(RESULTS_ROOT, "captures")
                os.makedirs(cdir, exist_ok=True)
                cpath = os.path.join(
                    cdir, "capture_" + time.strftime("%Y%m%d_%H%M%S")
                    + "_noisy.wav")
                audio = (np.column_stack([res["main"], res["ref"]])
                         if res["ref"] is not None else res["main"])
                dsp_pipeline.save_wav(cpath, audio, self.fs)
                saved = cpath
            except Exception as ex:  # noqa: BLE001
                saved = f"(raw save failed: {ex})"
            self.last_capture_path = saved
            self.statusbar.showMessage(f"Captured. Raw saved: {saved}")
            if self.v_autorun.isChecked():
                QtCore.QTimer.singleShot(400, self.on_run)
            else:
                QtWidgets.QMessageBox.information(
                    self, "Capture done",
                    res["desc"] + "\nRaw saved: " + saved
                    + "\nPress RUN PIPELINE.")
        self._start_worker(fn, on_done)

    @Slot(object)
    def on_live_chunk(self, arr):
        try:
            a = np.asarray(arr)
            if a.size == 0:
                return
            ch0 = ((a[:, 0] if a.ndim == 2 else a).astype(np.float32)
                   / 32768.0)
            peak = float(np.max(np.abs(ch0))) + 1e-12
            db = int(np.clip(20 * np.log10(peak), -60, 0))
            self.live_lvl.setValue(db)
            n = len(ch0)
            if n < len(self._wf_buf):
                self._wf_buf = np.concatenate(
                    [self._wf_buf[n:], ch0[-len(self._wf_buf):]])
            else:
                self._wf_buf = ch0[-len(self._wf_buf):]
            import scipy.signal as ss
            _, _, Sxx = ss.spectrogram(self._wf_buf, fs=self.fs,
                                       nperseg=256, noverlap=192)
            Sdb = 10 * np.log10(Sxx + 1e-12)
            if self._wf_img is None:
                self._wf_img = self.wf_ax.imshow(
                    Sdb, aspect="auto", origin="lower", cmap="inferno",
                    vmin=-80, vmax=0,
                    extent=[0, len(self._wf_buf) / self.fs, 0, 4000])
            else:
                self._wf_img.set_data(Sdb)
                self._wf_img.set_extent(
                    [0, len(self._wf_buf) / self.fs, 0, 4000])
            self.wf_canvas.draw_idle()
        except Exception:  # noqa: BLE001 — live meter must never break capture
            pass

    def on_load_wav(self):
        if self._busy():
            return
        p, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Drone WAV (stereo = main+ref, or mono main)", "",
            "WAV audio (*.wav)")
        if not p:
            return
        r = ""
        try:
            chans, _ = dsp_pipeline.load_wav_channels(p, self.fs)
        except Exception as ex:  # noqa: BLE001
            self.statusbar.showMessage(f"Load failed: {ex}")
            return
        stereo = len(chans) >= 2
        if not stereo:
            r, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Reference mic WAV? (Cancel = single-mic)", "",
                "WAV audio (*.wav)")

        def fn(w):
            try:
                if stereo:
                    n = min(len(chans[0]), len(chans[1]))
                    main, ref = chans[0][:n], chans[1][:n]
                    w.done.emit({
                        "main": main, "ref": ref, "clean": None,
                        "desc": f"file {os.path.basename(p)} "
                                "(stereo: L=main, R=ref)"})
                    return
                main, fs = dsp_pipeline.load_wav(p, self.fs)
                ref, desc = None, f"file {os.path.basename(p)}"
                if r:
                    ref, _ = dsp_pipeline.load_wav(r, self.fs)
                    n = min(len(main), len(ref))
                    main, ref = main[:n], ref[:n]
                    desc += f" + ref {os.path.basename(r)}"
                w.done.emit({"main": main, "ref": ref, "clean": None,
                             "desc": desc})
            except Exception as ex:  # noqa: BLE001
                w.error.emit(f"Load failed: {ex}")
        self._start_worker(fn, self._on_loaded)

    def on_demo(self):
        if self._busy():
            return
        self.statusbar.showMessage("Building demo 2-mic mix...")

        def fn(w):
            # synthetic demo (no sample wavs needed): known 2-mic mix
            rng = np.random.default_rng(0)
            n = 12 * self.fs
            t = np.arange(n) / self.fs
            from scipy.signal import sosfilt, butter
            sos = butter(4, 800 / (self.fs / 2), btype="low", output="sos")
            xn = sosfilt(sos, rng.standard_normal(n))
            xn += 0.6 * np.sin(2 * np.pi * 150 * t)
            xn /= np.max(np.abs(xn))
            h = np.zeros(256)
            h[4:20] = 0.4 * np.exp(-np.arange(16) / 8.0)
            y = np.convolve(xn, h)[:n]
            y /= np.max(np.abs(y))
            ph = np.cumsum(2 * np.pi * (120 + 30 * np.sin(2 * np.pi * 0.5 * t))
                           / self.fs)
            sp = (np.sin(ph) + 0.4 * np.sin(2 * ph)) * (t > 2)
            main, ref = dsp_pipeline.simulate_two_mics(sp, y, fs=self.fs)
            w.done.emit({"main": main, "ref": ref, "clean": 0.6 * sp,
                         "desc": "synthetic demo 2-mic (12 s)"})
        self._start_worker(fn, self._on_loaded)

    @Slot(object)
    def _on_loaded(self, res):
        self.main, self.ref = res["main"], res["ref"]
        self.clean_ref = res.get("clean")
        self.source_desc = res["desc"]
        self.v_input.setText("input: " + res["desc"])
        self.ind_input.set("INPUT READY", "info")
        self.statusbar.showMessage("Loaded. Press RUN PIPELINE.")

    # -- presets -------------------------------------------------------------------
    def on_preset_select(self, name):
        if name in (None, "", "(default)"):
            self.apply_opts(session_tools.default_opts())
            return
        try:
            self.apply_opts(session_tools.load_preset(name))
            self.statusbar.showMessage(f"Profile loaded: {name}")
        except Exception as ex:  # noqa: BLE001
            self.statusbar.showMessage(f"Profile load failed: {ex}")

    def on_preset_save(self):
        name, ok = QtWidgets.QInputDialog.getText(self, "Save profile",
                                                  "Airframe profile name:")
        if not ok or not name.strip():
            return
        try:
            path = session_tools.save_preset(name.strip(), self.collect_opts())
            self.cb_preset.blockSignals(True)
            if self.cb_preset.findText(
                    os.path.basename(path)[:-5]) < 0:
                self.cb_preset.addItem(os.path.basename(path)[:-5])
            self.cb_preset.setCurrentText(os.path.basename(path)[:-5])
            self.cb_preset.blockSignals(False)
            self.statusbar.showMessage(f"Profile saved: {path}")
        except Exception as ex:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Profile", str(ex))

    def on_preset_delete(self):
        name = self.cb_preset.currentText()
        if name == "(default)":
            return
        if QtWidgets.QMessageBox.question(
                self, "Delete profile",
                f"Delete airframe profile '{name}'?") \
                != QtWidgets.QMessageBox.Yes:
            return
        if session_tools.delete_preset(name):
            self.cb_preset.blockSignals(True)
            self.cb_preset.removeItem(self.cb_preset.findText(name))
            self.cb_preset.setCurrentIndex(0)
            self.cb_preset.blockSignals(False)

    # -- run --------------------------------------------------------------------------
    def on_run(self):
        if self._busy():
            QtWidgets.QMessageBox.warning(self, "Busy",
                                          "A task is already running.")
            return
        if self.main is None:
            QtWidgets.QMessageBox.warning(self, "No input",
                                          "Capture, load, or demo first.")
            return
        try:
            opts = self.collect_opts()
        except (ValueError, AssertionError):
            QtWidgets.QMessageBox.critical(self, "Input",
                                           "Check numeric pipeline options.")
            return
        if self.ref is None and opts["use_nlms"]:
            QtWidgets.QMessageBox.information(
                self, "Single-mic mode",
                "No reference mic: adaptive filter skipped, "
                "notch + post-filter + AI run on the main mic.")
        self.on_stop()
        main, ref, clean = self.main, self.ref, self.clean_ref
        self.prog.setValue(0)
        self.ind_ai.set("PROCESSING", "warn")
        self.statusbar.showMessage("Running pipeline ...")

        def fn(w):
            def prog(label, frac):
                bounds = {"NLMS": (0.0, 0.6), "FBLMS": (0.0, 0.6),
                          "DTD": (0.0, 0.1), "Notch": (0.6, 0.7),
                          "Post-filter": (0.7, 0.8)}.get(label, (0.8, 0.9))
                w.progress.emit(bounds[0] + frac * (bounds[1] - bounds[0]))
                w.status.emit(f"{label} ... {frac*100:.0f}%")
            dsp_kw = {"use_nlms": opts["use_nlms"],
                      "notch_freqs": opts["notch_freqs"],
                      "notch_qs": opts["notch_qs"],
                      "postfilter": opts["postfilter"],
                      "hf_gain_db": opts["hf_gain_db"],
                      "input_gain_db": opts["input_gain_db"],
                      "taps": opts["taps"], "block": opts["block"],
                      "mu_min": opts["mu_min"], "mu_max": opts["mu_max"],
                      "vss": opts["vss"], "dtd": opts["dtd"],
                      "dtd_thresh": opts["dtd_thresh"],
                      "wind_freeze": opts["wind_freeze"],
                      "wind_ratio": opts["wind_ratio"],
                      "progress_cb": prog}
            res = dsp_advanced.run_advanced_pipeline(main, ref, fs=self.fs,
                                                     **dsp_kw)
            stages = res["stages"]
            ai_info = "AI disabled by user."
            if opts["use_ai"]:
                w.status.emit("AI post-filter ...")
                ai_out, ai_info = ai_postfilter.enhance_stages(
                    stages, self.fs, prefer=opts["ai_prefer"])
                stages["ai_out"] = np.asarray(ai_out, dtype=np.float64)
                w.progress.emit(0.92)
            res["ai_info"] = ai_info
            res["opts"] = {k: (list(v) if isinstance(v, tuple) else v)
                           for k, v in opts.items()}
            res["clean_ref"] = clean
            sdir, files = self._save_session(stages, res)
            w.progress.emit(1.0)
            w.done.emit({"res": res, "sdir": sdir, "files": files})
        self._start_worker(fn, self._on_finished)

    def _save_session(self, stages, res):
        stamp = time.strftime("session_%Y%m%d_%H%M%S")
        sdir = os.path.join(RESULTS_ROOT, stamp)
        os.makedirs(sdir, exist_ok=True)
        files = {}
        for key, sig in stages.items():
            fp = os.path.join(sdir, f"{key}.wav")
            dsp_pipeline.save_wav(fp, sig, self.fs)
            files[key] = fp
        figs = {
            "01_signals_time": app_plots.fig_time_domain(stages, self.fs),
            "02_fft_comparison": app_plots.fig_fft_comparison(stages, self.fs),
            "03_spectrogram_noisy": app_plots.fig_spectrogram(
                stages["noisy"], self.fs, "Spectrogram - noisy input"),
            "04_spectrogram_final": app_plots.fig_spectrogram(
                stages.get("ai_out", stages["dsp_out"]), self.fs,
                "Spectrogram - final output"),
        }
        vmask = res.get("vad_mask", res.get("dt_mask"))
        if vmask is not None:
            figs["05_vad_mask"] = app_plots.fig_vad_mask(stages["noisy"],
                                                         vmask, self.fs)
        if res.get("mu_trace") is not None and len(res["mu_trace"]):
            from matplotlib.figure import Figure
            fig = Figure(figsize=(8, 2.6), dpi=100)
            ax = fig.subplots(1, 1)
            ax.plot(res["mu_trace"], color="#22D3EE", linewidth=1)
            ax.set_title("VSS step size over blocks", color="#f0f6fc",
                         fontsize=10)
            ax.set_xlabel("block")
            ax.set_facecolor("#161b22")
            fig.patch.set_facecolor("#0d1117")
            fig.tight_layout()
            figs["05b_mu_trace"] = fig
        for name, fig in figs.items():
            fig.savefig(os.path.join(sdir, name + ".png"), dpi=120,
                        facecolor=fig.get_facecolor())
        metrics = self._compute_metrics(stages, res.get("clean_ref"))
        if metrics.get("seg_snr_db"):
            figs["06_snr_summary"] = app_plots.fig_metric_bars(
                metrics["seg_snr_db"], "Segmental SNR (dB)",
                "SNR improvement - pipeline stages")
            figs["06_snr_summary"].savefig(
                os.path.join(sdir, "06_snr_summary.png"), dpi=120,
                facecolor="#0d1117")
        else:
            figs["06_levels"] = app_plots.fig_metric_bars(
                metrics["level_db"], "Level (dBFS)",
                "Output level per stage (no clean ref)")
            figs["06_levels"].savefig(
                os.path.join(sdir, "06_levels.png"), dpi=120,
                facecolor="#0d1117")
        with open(os.path.join(sdir, "metrics.json"), "w") as f:
            json.dump({"metrics": metrics, "notes": res["notes"],
                       "ai": res["ai_info"], "opts": res.get("opts", {}),
                       "source": self.source_desc}, f, indent=2)
        with open(os.path.join(sdir, "notes.txt"), "w") as f:
            f.write(f"source: {self.source_desc}\n")
            f.write("\n".join(res["notes"]) + "\n")
            f.write(res["ai_info"] + "\n")
        res["metrics"] = metrics
        res["figs"] = figs
        try:
            pdf = session_tools.make_pdf_report(sdir)
            res["pdf"] = pdf
        except Exception as ex:  # noqa: BLE001
            res["pdf"] = f"PDF failed: {ex}"
        return sdir, files

    def _compute_metrics(self, stages, clean):
        out = {"seg_snr_db": {}, "full": {}, "level_db": {}}
        for key, sig in stages.items():
            out["level_db"][key] = round(_rms_db(sig), 2)
        if clean is not None:
            for key, sig in stages.items():
                try:
                    m = dsp_pipeline.compute_metrics(clean, sig, self.fs)
                    out["full"][key] = {
                        k: (round(v, 3) if isinstance(v, float) else v)
                        for k, v in m.items()}
                    if isinstance(m.get("seg_snr_db"), float):
                        out["seg_snr_db"][key] = round(m["seg_snr_db"], 2)
                except Exception:  # noqa: BLE001
                    pass
        return out

    @Slot(object)
    def _on_finished(self, payload):
        res = payload["res"]
        self.results = res
        self.session_dir = payload["sdir"]
        self.stage_files = payload["files"]
        m = res["metrics"]
        self.stage_names["ai_out"].setText(AI_LABELS.get(
            (res.get("opts") or {}).get("ai_prefer", "auto"),
            AI_LABELS["auto"]))
        for key in self.stage_rows:
            self._set_row_state(key, key in self.stage_files)
            if key in m["level_db"]:
                self.stage_levels[key].setText(
                    f"{m['level_db'][key]:.1f} dBFS")
        final_key = "ai_out" if "ai_out" in m["level_db"] else "dsp_out"
        self.card_reduction.set(
            f"{m['level_db'].get('noisy', 0.0) - m['level_db'].get(final_key, 0.0):.1f}")
        if m["seg_snr_db"] and final_key in m["seg_snr_db"]:
            self.card_segsnr.set(f"{m['seg_snr_db'][final_key]:.1f}")
        else:
            self.card_segsnr.set("--")
        stoi = (m["full"].get(final_key, {}) or {}).get("stoi")
        self.card_stoi.set(f"{stoi:.3f}" if isinstance(stoi, float) else "--")
        self.card_session.set(os.path.basename(self.session_dir or "none"))
        if "bypassed" in res["ai_info"] or "disabled" in res["ai_info"]:
            self.ind_ai.set("AI BYPASS", "warn")
        else:
            self.ind_ai.set("AI DONE", "ok")
        for i in reversed(range(self.graphs_lay.count())):
            w = self.graphs_lay.itemAt(i).widget()
            if w is not None:
                w.setParent(None)
        for name, fig in res["figs"].items():
            lab = QtWidgets.QLabel(name.replace("_", " "))
            self.graphs_lay.addWidget(lab)
            canvas = FigureCanvasQTAgg(fig)
            wpx, hpx = (fig.get_size_inches() * fig.dpi).astype(int)
            canvas.setMinimumSize(wpx, hpx)  # force scroll overflow
            self.graphs_lay.addWidget(canvas)
        self.txt.clear()
        self.txt.append(f"source: {self.source_desc}")
        self.txt.append(f"session: {self.session_dir}")
        self.txt.append("")
        self.txt.append("-- pipeline --")
        for n in res["notes"]:
            self.txt.append(n)
        self.txt.append(res["ai_info"])
        self.txt.append(f"PDF: {res.get('pdf', '?')}")
        self.txt.append("")
        if m["seg_snr_db"]:
            self.txt.append("-- seg-SNR (dB) --")
            for k, v in m["seg_snr_db"].items():
                self.txt.append(f"  {k:10s} {v:.2f}")
        else:
            self.txt.append("-- levels dBFS (no clean reference) --")
            for k, v in m["level_db"].items():
                self.txt.append(f"  {k:10s} {v:.2f}")
        self.statusbar.showMessage(f"Done. Session saved: {self.session_dir}")
        self.tabs.setCurrentIndex(0)
        QtWidgets.QMessageBox.information(self, "Pipeline done",
                                          f"Session saved to:\n{self.session_dir}")

    def _set_row_state(self, key, on):
        bp, bs = self.stage_rows[key]
        bp.setEnabled(on)
        bs.setEnabled(on)

    # -- playback ------------------------------------------------------------
    def on_play(self, key):
        path = self.stage_files.get(key)
        if not path:
            return
        self.on_stop()
        if HAVE_QT_AUDIO and self._player is not None:
            self._player.setSource(
                QtCore.QUrl.fromLocalFile(os.path.abspath(path)))
            self._player.play()
            self.statusbar.showMessage(f"Playing: {os.path.basename(path)}")
        else:
            try:
                import winsound
                winsound.PlaySound(path, winsound.SND_FILENAME
                                   | winsound.SND_ASYNC)
            except Exception as ex:  # noqa: BLE001
                QtWidgets.QMessageBox.critical(self, "Playback", str(ex))

    def on_stop(self):
        if HAVE_QT_AUDIO and self._player is not None:
            self._player.stop()
        else:
            try:
                import winsound
                winsound.PlaySound(None, winsound.SND_PURGE)
            except Exception:  # noqa: BLE001
                pass

    def on_save_stage(self, key):
        src = self.stage_files.get(key)
        if not src or not os.path.isfile(src):
            QtWidgets.QMessageBox.information(self, "Save",
                                              "No audio for that stage yet.")
            return
        dst, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save stage WAV", f"{key}.wav", "WAV audio (*.wav)")
        if dst:
            try:
                shutil.copyfile(src, dst)
            except OSError as ex:
                QtWidgets.QMessageBox.critical(self, "Save", str(ex))
                return
            self.statusbar.showMessage(f"Saved {key} -> {dst}")

    def on_open_folder(self):
        if self.session_dir and os.path.isdir(self.session_dir):
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(self.session_dir))
        else:
            QtWidgets.QMessageBox.information(self, "Sessions",
                                              "No session saved yet.")

    def on_export_pdf(self):
        if not self.session_dir:
            QtWidgets.QMessageBox.information(self, "PDF", "Run first.")
            return
        try:
            pdf = session_tools.make_pdf_report(self.session_dir)
            self.statusbar.showMessage(f"PDF: {pdf}")
            QtWidgets.QMessageBox.information(self, "PDF report",
                                              f"Saved:\n{pdf}")
        except Exception as ex:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "PDF", str(ex))

    # -- batch tab ---------------------------------------------------------------
    def _pick_batch_in(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Input folder")
        if d:
            self._batch_in = d
            self.b_in.setText(d)

    def _pick_batch_out(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Output folder")
        if d:
            self._batch_out = d
            self.b_out.setText(d)

    def on_batch(self):
        if not self._batch_in or not self._batch_out:
            QtWidgets.QMessageBox.warning(self, "Batch",
                                          "Pick input and output folders.")
            return
        try:
            opts = self.collect_opts()
        except (ValueError, AssertionError):
            QtWidgets.QMessageBox.critical(self, "Batch",
                                           "Check numeric options.")
            return
        src, dst = self._batch_in, self._batch_out
        self.batch_prog.setValue(0)

        def fn(w):
            try:
                rows, csvp = session_tools.run_batch(
                    src, dst, opts,
                    progress_cb=lambda msg, f: (w.status.emit(msg),
                                                w.progress.emit(f)))
            except Exception as ex:  # noqa: BLE001
                w.error.emit(str(ex))
                return
            w.done.emit({"rows": rows, "csv": csvp})

        def on_done(res):
            self._batch_csv = res["csv"]
            rows = res["rows"]
            self.batch_table.setRowCount(len(rows))
            for i, r in enumerate(rows):
                vals = [r.get("file", ""), r.get("mode", ""),
                        str(r.get("in_dBFS", "")), str(r.get("out_dBFS", "")),
                        str(r.get("reduction_dB", "")),
                        str(r.get("dsp_out_segSNR", r.get("out_dBFS", "")))]
                for j, v in enumerate(vals):
                    self.batch_table.setItem(i, j,
                                             QtWidgets.QTableWidgetItem(v))
            self.statusbar.showMessage(f"Batch done: {res['csv']}")
            QtWidgets.QMessageBox.information(self, "Batch",
                                              f"{len(rows)} files.\n{res['csv']}")
        if not self._start_worker(fn, on_done,
                                     progress_sink=self.batch_prog):
            return

    def _open_batch_csv(self):
        if self._batch_csv and os.path.isfile(self._batch_csv):
            QtGui.QDesktopServices.openUrl(
                QtCore.QUrl.fromLocalFile(self._batch_csv))

    # -- compare tab ---------------------------------------------------------------
    def _pick_session(self, which):
        d = QtWidgets.QFileDialog.getExistingDirectory(
            self, f"Session {which} folder", RESULTS_ROOT)
        if not d:
            return
        if which == "A":
            self._sess_a = d
            self.c_a.setText(os.path.basename(d))
        else:
            self._sess_b = d
            self.c_b.setText(os.path.basename(d))
        if self._sess_a and self._sess_b:
            self._fill_compare()

    def _load_metrics(self, sdir):
        with open(os.path.join(sdir, "metrics.json")) as f:
            return json.load(f)

    def _fill_compare(self):
        try:
            ma = self._load_metrics(self._sess_a)
            mb = self._load_metrics(self._sess_b)
        except Exception as ex:  # noqa: BLE001
            QtWidgets.QMessageBox.critical(self, "Compare", str(ex))
            return
        ma = ma if isinstance(ma, dict) else {}
        mb = mb if isinstance(mb, dict) else {}
        fa = (ma.get("metrics", {}) or {}).get("full", {}) or {}
        fb = (mb.get("metrics", {}) or {}).get("full", {}) or {}
        la = (ma.get("metrics", {}) or {}).get("level_db", {}) or {}
        lb = (mb.get("metrics", {}) or {}).get("level_db", {}) or {}
        rows = []
        stages = sorted(set(list(fa) + list(fb) + list(la) + list(lb)))
        for st in stages:
            for metric in ("seg_snr_db", "si_sdr_db", "stoi"):
                va = (fa.get(st, {}) or {}).get(metric)
                vb = (fb.get(st, {}) or {}).get(metric)
                if isinstance(va, bool) or isinstance(vb, bool):
                    continue
                if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                    rows.append((f"{st} {metric}", va, vb, vb - va))
            if st in la and st in lb:
                va, vb = la[st], lb[st]
                if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                    rows.append((f"{st} dBFS", va, vb, vb - va))
        self.cmp_table.setRowCount(len(rows))
        for i, (name, va, vb, dd) in enumerate(rows):
            fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
            self.cmp_table.setItem(i, 0, QtWidgets.QTableWidgetItem(name))
            self.cmp_table.setItem(i, 1, QtWidgets.QTableWidgetItem(fmt(va)))
            self.cmp_table.setItem(i, 2, QtWidgets.QTableWidgetItem(fmt(vb)))
            it = QtWidgets.QTableWidgetItem(fmt(dd))
            if isinstance(dd, float):
                it.setForeground(QtGui.QColor(qt_theme.OK if dd >= 0
                                              else qt_theme.ERR))
            self.cmp_table.setItem(i, 3, it)
        oa = ma.get("opts", {}) or {}
        ob = mb.get("opts", {}) or {}
        if not isinstance(oa, dict):
            oa = {}
        if not isinstance(ob, dict):
            ob = {}
        lines = ["-- parameter diff (A vs B) --"]
        for k in sorted(set(list(oa) + list(ob))):
            va, vb = oa.get(k, "?"), ob.get(k, "?")
            mark = "  " if va == vb else " *"
            lines.append(f"{mark} {k}: {va}  vs  {vb}")
        lines.append("(* = differs)")
        lines.append(f"A ai: {ma.get('ai', '?')}")
        lines.append(f"B ai: {mb.get('ai', '?')}")
        self.cmp_params.setPlainText("\n".join(lines))

    def closeEvent(self, event):
        try:
            self.on_stop()
            if self._thread is not None and self._thread.isRunning():
                self._thread.quit()
                self._thread.wait(2000)
        except Exception:  # noqa: BLE001
            pass
        event.accept()


def _selftest(path):
    """Headless check of the frozen exe: DSP + every AI backend on a stereo
    WAV. Usage: DroneAudioQt.exe --selftest capture.wav  (writes selftest.log
    and selftest_<backend>.wav next to the exe)."""
    import traceback
    base = (os.path.dirname(sys.executable) if getattr(sys, "frozen", False)
            else os.path.dirname(os.path.abspath(__file__)))
    log = open(os.path.join(base, "selftest.log"), "w", encoding="utf8")

    def P(*a):
        print(*a, file=log, flush=True)
    try:
        try:
            import torch
            P("torch", torch.__version__, "cuda", torch.cuda.is_available())
        except Exception as ex:  # noqa: BLE001
            P("torch import failed:", ex)
        ch, _ = dsp_pipeline.load_wav_channels(path, 16000)
        main_, ref = ch[0], (ch[1] if len(ch) > 1 else None)
        o = session_tools.default_opts()
        o = session_tools.clean_opts(o)
        t = time.time()
        res = dsp_advanced.run_advanced_pipeline(
            main_, ref, fs=16000, notch_freqs=o["notch_freqs"],
            notch_qs=o["notch_qs"], dtd_thresh=2.0)
        P("DSP done", round(time.time() - t, 1), "s")
        for pref in (o["ai_prefer"], "clearvoice", "auto"):
            t = time.time()
            y, info = ai_postfilter.enhance_stages(res["stages"], 16000,
                                                   prefer=pref)
            P(pref, round(time.time() - t, 1), "s |", info)
            dsp_pipeline.save_wav(os.path.join(base, f"selftest_{pref}.wav"),
                                  np.asarray(y, dtype=np.float64), 16000)
        P("SELFTEST DONE")
    except Exception:  # noqa: BLE001
        P("SELFTEST FAILED " + traceback.format_exc())
    log.close()


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "--selftest":
        _selftest(sys.argv[2])
        return
    app = QtWidgets.QApplication(sys.argv)
    qt_theme.apply_theme(app)
    win = App()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
