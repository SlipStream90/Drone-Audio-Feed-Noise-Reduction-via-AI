"""Drone Audio GCS - denoiser dashboard (Tkinter, PyInstaller-ready .exe).

Chain: ESP32 WiFi stereo capture -> notch + NLMS + post-filter DSP ->
DPDFNet AI post-filter -> graphs + playable/saveable audio logs.

Run from source :  python drone_app_tk.py
Build exe (Win)  :  build_exe.bat   (or: pyinstaller --noconfirm --windowed
                   --name DroneAudioApp drone_app_tk.py)

Presentation lives in ui_theme.py (dark drone-GCS theme + reusable
StatusIndicator / TelemetryCard / SectionPanel). All capture / DSP / AI /
plot backends are unchanged - only widgets were restyled.
"""

import json
import os
import queue
import shutil
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

import esp32_client
import dsp_pipeline
import ai_postfilter
import app_plots
import ui_theme
from ui_theme import StatusIndicator, TelemetryCard, SectionPanel

try:
    import winsound
    HAVE_WINSOUND = True
except ImportError:
    HAVE_WINSOUND = False

RESULTS_ROOT = os.path.join(HERE, "results_live")
STAGE_LABELS = [("noisy", "1. Noisy input (L main)"),
                ("nlms", "2. After NLMS"),
                ("notched", "3. After NLMS + notch"),
                ("dsp_out", "4. After DSP post-filter"),
                ("ai_out", "5. Final AI output")]


class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Drone Audio GCS - NLMS + AI Denoiser")
        self.geometry("1280x800")
        self.minsize(1080, 680)
        self.configure(background=ui_theme.BG)
        self.font = ui_theme.apply_theme(self)

        self.msg_q = queue.Queue()
        self.worker = None

        # audio state (float64, 16 kHz)
        self.fs = dsp_pipeline.FS
        self.main = None
        self.ref = None
        self.clean_ref = None   # only in demo mode (for STOI/SNR metrics)
        self.source_desc = "no input yet"
        self.results = None     # run_full_pipeline output + ai
        self.session_dir = None
        self.stage_files = {}   # stage key -> wav path

        self._build_ui()
        self._tick_clock()
        self._poll_queue()

    # -- UI construction -------------------------------------------------
    def _build_ui(self):
        self._build_header()
        body = ttk.Frame(self, style="App.TFrame")
        body.pack(fill="both", expand=True, padx=10, pady=(0, 6))
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)

        sidebar = ttk.Frame(body, style="Panel.TFrame", width=300)
        sidebar.grid(row=0, column=0, sticky="nsw", padx=(0, 8))
        sidebar.grid_propagate(False)
        self._build_sidebar(sidebar)

        main = ttk.Frame(body, style="App.TFrame")
        main.grid(row=0, column=1, sticky="nsew")
        main.columnconfigure(0, weight=1)
        main.rowconfigure(1, weight=1)
        self._build_cards_row(main)
        self.nb = ttk.Notebook(main)
        self.nb.grid(row=1, column=0, sticky="nsew", pady=(8, 0))

        self.tab_stages = ttk.Frame(self.nb, style="App.TFrame")
        self.tab_graphs = ttk.Frame(self.nb, style="App.TFrame")
        self.tab_metrics = ttk.Frame(self.nb, style="App.TFrame")
        self.nb.add(self.tab_stages, text="  Audio stages  ")
        self.nb.add(self.tab_graphs, text="  Graphs  ")
        self.nb.add(self.tab_metrics, text="  Metrics & log  ")

        self._build_stages_tab()
        self._build_metrics_tab()

        self.status = tk.StringVar(
            value="Ready. Connect to ESP32 or load audio.")
        ttk.Label(self, textvariable=self.status, style="Muted.TLabel",
                  anchor="w").pack(fill="x", side="bottom", padx=12, pady=4)

    def _build_header(self):
        bar = ttk.Frame(self, style="Panel.TFrame", height=56)
        bar.pack(fill="x", padx=10, pady=(10, 8))
        bar.pack_propagate(False)

        left = ttk.Frame(bar, style="Panel.TFrame")
        left.pack(side="left", fill="y")
        ttk.Label(left, text="◢ DRONE AUDIO GCS", style="Title.TLabel").pack(
            anchor="w", padx=12, pady=(6, 0))
        ttk.Label(left, text="ESP32 stereo feed  •  Notch + NLMS + DPDFNet AI",
                  style="Panel.Muted.TLabel").pack(anchor="w", padx=12)

        right = ttk.Frame(bar, style="Panel.TFrame")
        right.pack(side="right", fill="y", padx=8)
        self.ind_link = StatusIndicator(right, "●  LINK DOWN", "off")
        self.ind_link.pack(side="left", padx=4, pady=10)
        self.ind_input = StatusIndicator(right, "●  NO INPUT", "off")
        self.ind_input.pack(side="left", padx=4, pady=10)
        self.ind_ai = StatusIndicator(right, "●  AI IDLE", "off")
        self.ind_ai.pack(side="left", padx=4, pady=10)
        self.clock = tk.StringVar(value="--:--:--")
        ttk.Label(right, textvariable=self.clock,
                  style="Panel.Muted.TLabel").pack(side="left", padx=(10, 6),
                                                   pady=10)

    def _tick_clock(self):
        self.clock.set(time.strftime("%H:%M:%S"))
        self.after(1000, self._tick_clock)

    def _build_cards_row(self, parent):
        row = ttk.Frame(parent, style="App.TFrame")
        row.grid(row=0, column=0, sticky="ew")
        for i in range(4):
            row.columnconfigure(i, weight=1, uniform="cards")
        self.card_reduction = TelemetryCard(row, "NOISE REDUCTION", "--", "dB")
        self.card_segsnr = TelemetryCard(row, "FINAL SEG-SNR", "--", "dB")
        self.card_stoi = TelemetryCard(row, "FINAL STOI", "--")
        self.card_session = TelemetryCard(row, "SESSION", "none")
        for i, c in enumerate((self.card_reduction, self.card_segsnr,
                               self.card_stoi, self.card_session)):
            c.grid(row=0, column=i, sticky="ew", padx=(0, 8) if i < 3 else 0)

    def _build_sidebar(self, p):
        f1 = SectionPanel(p, "Link / Capture")
        f1.pack(fill="x", padx=8, pady=6)
        self.e_host = self._row_entry(f1, "ESP32 IP", "192.168.4.1")
        self.e_port = self._row_entry(f1, "Port", "8000")
        r = ttk.Frame(f1, style="Panel.TFrame")
        r.pack(fill="x", pady=2)
        ttk.Label(r, text="Channels", style="Panel.TLabel",
                  width=12).pack(side="left")
        self.cb_ch = ttk.Combobox(r, values=["Stereo (main+ref)", "Mono"],
                                  state="readonly", width=18)
        self.cb_ch.current(0)
        self.cb_ch.pack(side="left", fill="x", expand=True)
        self.e_secs = self._row_entry(f1, "Seconds", "8")
        self.v_framed = tk.BooleanVar(value=True)
        ttk.Checkbutton(f1, text="Framed stream (MAGIC header)",
                        variable=self.v_framed).pack(anchor="w", pady=2)
        b = ttk.Frame(f1, style="Panel.TFrame")
        b.pack(fill="x", pady=(6, 2))
        ttk.Button(b, text="Test link",
                   command=self.on_test).pack(side="left", expand=True,
                                              fill="x", padx=(0, 4))
        ttk.Button(b, text="Capture live",
                   command=self.on_capture).pack(side="left", expand=True,
                                                 fill="x")

        f2 = SectionPanel(p, "Input")
        f2.pack(fill="x", padx=8, pady=6)
        b2 = ttk.Frame(f2, style="Panel.TFrame")
        b2.pack(fill="x", pady=2)
        ttk.Button(b2, text="Load WAV...",
                   command=self.on_load_wav).pack(side="left", expand=True,
                                                  fill="x", padx=(0, 4))
        ttk.Button(b2, text="Demo 2-mic",
                   command=self.on_demo).pack(side="left", expand=True,
                                              fill="x")
        self.v_input = tk.StringVar(value="input: none")
        ttk.Label(f2, textvariable=self.v_input, style="Panel.Muted.TLabel",
                  wraplength=250).pack(anchor="w", pady=(4, 0))

        f3 = SectionPanel(p, "Pipeline")
        f3.pack(fill="x", padx=8, pady=6)
        self.v_nlms = tk.BooleanVar(value=True)
        ttk.Checkbutton(f3, text="NLMS adaptive filter (needs ref mic)",
                        variable=self.v_nlms).pack(anchor="w", pady=1)
        self.e_taps = self._row_entry(f3, "NLMS taps", "256")
        self.e_mu = self._row_entry(f3, "NLMS mu", "0.05")
        self.e_notch = self._row_entry(f3, "Notch Hz", "1450,1550,3000")
        self.e_vad = self._row_entry(f3, "VAD factor", "3.0")
        self.e_gain = self._row_entry(f3, "Input gain dB", "0.0")
        ttk.Label(f3, text="boosts quiet feeds, auto peak-limits",
                  style="Panel.Muted.TLabel").pack(anchor="w", padx=6)
        r3 = ttk.Frame(f3, style="Panel.TFrame")
        r3.pack(fill="x", pady=2)
        ttk.Label(r3, text="Post-filter", style="Panel.TLabel",
                  width=12).pack(side="left")
        self.v_post = tk.StringVar(value="specsub")
        ttk.Radiobutton(r3, text="SpecSub", value="specsub",
                        variable=self.v_post).pack(side="left")
        ttk.Radiobutton(r3, text="Wiener", value="wiener",
                        variable=self.v_post).pack(side="left")
        self.v_ai = tk.BooleanVar(value=True)
        ttk.Checkbutton(f3, text="AI post-filter (DPDFNet)",
                        variable=self.v_ai).pack(anchor="w", pady=1)
        r4 = ttk.Frame(f3, style="Panel.TFrame")
        r4.pack(fill="x", pady=2)
        ttk.Label(r4, text="AI backend", style="Panel.TLabel",
                  width=12).pack(side="left")
        self.cb_ai = ttk.Combobox(
            r4, values=["auto", "torch", "finetuned_onnx", "onnx_base"],
            state="readonly", width=16)
        self.cb_ai.current(0)
        self.cb_ai.pack(side="left", fill="x", expand=True)

        act = SectionPanel(p, "Actions")
        act.pack(fill="x", padx=8, pady=6)
        ttk.Button(act, text="▶  RUN PIPELINE", style="Accent.TButton",
                   command=self.on_run).pack(fill="x", pady=2)
        self.prog = ttk.Progressbar(act, mode="determinate", maximum=100,
                                    style="Horizontal.TProgressbar")
        self.prog.pack(fill="x", pady=(6, 2))

    def _row_entry(self, parent, label, default):
        r = ttk.Frame(parent, style="Panel.TFrame")
        r.pack(fill="x", pady=2)
        ttk.Label(r, text=label, style="Panel.TLabel",
                  width=12).pack(side="left")
        e = ttk.Entry(r, width=20)
        e.insert(0, default)
        e.pack(side="left", fill="x", expand=True)
        return e

    def _build_stages_tab(self):
        top = ttk.Frame(self.tab_stages, style="App.TFrame")
        top.pack(fill="x", padx=10, pady=(10, 4))
        ttk.Label(top, text="Pipeline stages — play or save each as WAV.",
                  style="Muted.TLabel").pack(side="left")
        ttk.Button(top, text="■  Stop playback", style="Danger.TButton",
                   command=self.on_stop).pack(side="right")
        self.stage_rows = {}
        self.stage_levels = {}
        for key, label in STAGE_LABELS:
            card = ttk.Frame(self.tab_stages, style="Card.TFrame", padding=8)
            card.pack(fill="x", padx=10, pady=4)
            ttk.Label(card, text=label, style="Card.TLabel",
                      width=28).pack(side="left")
            lvl = tk.StringVar(value="-- dBFS")
            ttk.Label(card, textvariable=lvl, style="Card.Muted.TLabel",
                      width=12).pack(side="left", padx=6)
            self.stage_levels[key] = lvl
            bp = ttk.Button(card, text="▶  Play", width=10,
                            command=lambda k=key: self.on_play(k))
            bp.pack(side="right", padx=2)
            bs = ttk.Button(card, text="Save as...",
                            command=lambda k=key: self.on_save_stage(k))
            bs.pack(side="right", padx=2)
            self.stage_rows[key] = (bp, bs)
            self._set_row_state(key, False)

    def _build_metrics_tab(self):
        self.txt = tk.Text(self.tab_metrics, wrap="word",
                           font=("Consolas", 9), background=ui_theme.CARD,
                           foreground=ui_theme.TEXT, insertbackground="white",
                           relief="flat", borderwidth=0, padx=10, pady=10)
        self.txt.pack(fill="both", expand=True, padx=10, pady=(10, 6))
        b = ttk.Frame(self.tab_metrics, style="App.TFrame")
        b.pack(fill="x", padx=10, pady=(0, 10))
        ttk.Button(b, text="Open session folder",
                   command=self.on_open_folder).pack(side="left")

    # -- queue pump --------------------------------------------------------
    def _poll_queue(self):
        try:
            while True:
                msg = self.msg_q.get_nowait()
                self._handle_msg(msg)
        except queue.Empty:
            pass
        self.after(120, self._poll_queue)

    def _handle_msg(self, msg):
        kind = msg[0]
        if kind == "status":
            self.status.set(msg[1])
        elif kind == "progress":
            self.prog["value"] = msg[1] * 100.0
        elif kind == "captured":
            _, main, ref, desc = msg
            self.main, self.ref, self.source_desc = main, ref, desc
            self.clean_ref = None
            self.v_input.set("input: " + desc)
            self.ind_link.set("●  LINK OK", "ok")
            self.ind_input.set("●  INPUT READY", "info")
            self.status.set("Captured: " + desc + ". Press RUN PIPELINE.")
            messagebox.showinfo("Capture done", desc)
        elif kind == "loaded":
            _, main, ref, clean, desc = msg
            self.main, self.ref = main, ref
            self.clean_ref = clean
            self.source_desc = desc
            self.v_input.set("input: " + desc)
            self.ind_input.set("●  INPUT READY", "info")
            self.status.set("Loaded: " + desc + ". Press RUN PIPELINE.")
        elif kind == "finished":
            self._on_finished(msg[1])
        elif kind == "error":
            self.prog["value"] = 0
            self.status.set("Error: " + msg[1])
            self.ind_link.set("●  LINK FAIL", "err")
            messagebox.showerror("Error", msg[1])

    # -- actions (backend logic unchanged) -----------------------------------
    def _busy(self):
        return self.worker is not None and self.worker.is_alive()

    def on_test(self):
        if self._busy():
            return
        host, port = self.e_host.get().strip(), self.e_port.get().strip()
        self.status.set(f"Testing {host}:{port} ...")
        self.ind_link.set("●  LINK ...", "warn")

        def job():
            try:
                c = esp32_client.ESP32AudioClient(host, int(port))
                c.test_connection()
                self.msg_q.put(("status", f"Link OK: {host}:{port} reachable."))
                # indicator flips to ok on next capture; keep probing state
            except Exception as ex:
                self.msg_q.put(("error", f"Cannot reach ESP32 at "
                                         f"{host}:{port}: {ex}"))
        threading.Thread(target=job, daemon=True).start()

    def on_capture(self):
        if self._busy():
            messagebox.showwarning("Busy", "A task is already running.")
            return
        try:
            secs = float(self.e_secs.get())
            port = int(self.e_port.get())
            assert secs > 0
        except (ValueError, AssertionError):
            messagebox.showerror("Input", "Seconds and port must be numbers.")
            return
        host = self.e_host.get().strip()
        stereo = self.cb_ch.get().startswith("Stereo")
        framed = self.v_framed.get()
        self.prog["value"] = 0
        self.ind_link.set("●  CAPTURING", "warn")
        self.status.set(f"Capturing {secs:.0f}s from {host}:{port} ...")
        q = self.msg_q

        def job():
            try:
                raw = esp32_client.quick_capture(
                    host, port, secs, sample_rate=self.fs,
                    channels=2 if stereo else 1, framed=framed,
                    progress_cb=lambda f: q.put(("progress", f * 0.99)))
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
                    ref = None
                    desc = (f"ESP32 mono {len(main)/self.fs:.1f}s "
                            f"@ {host}")
                q.put(("progress", 1.0))
                q.put(("captured", main, ref, desc))
            except Exception as ex:
                q.put(("error", str(ex)))
        self.worker = threading.Thread(target=job, daemon=True)
        self.worker.start()

    def on_load_wav(self):
        if self._busy():
            return
        p = filedialog.askopenfilename(
            filetypes=[("WAV audio", "*.wav"), ("All files", "*.*")])
        if not p:
            return
        self._load_with_optional_ref(p)

    def _load_with_optional_ref(self, p):
        r = filedialog.askopenfilename(
            title="Reference mic WAV? (Cancel = single-mic)",
            filetypes=[("WAV audio", "*.wav"), ("All files", "*.*")])
        q = self.msg_q

        def job():
            try:
                main, fs = dsp_pipeline.load_wav(p, self.fs)
                ref = None
                desc = f"file {os.path.basename(p)} ({len(main)/fs:.1f}s)"
                if r:
                    ref, _ = dsp_pipeline.load_wav(r, self.fs)
                    n = min(len(main), len(ref))
                    main, ref = main[:n], ref[:n]
                    desc += f" + ref {os.path.basename(r)}"
                q.put(("loaded", main, ref, None, desc))
            except Exception as ex:
                q.put(("error", f"Load failed: {ex}"))
        self.worker = threading.Thread(target=job, daemon=True)
        self.worker.start()

    def on_demo(self):
        if self._busy():
            return
        q = self.msg_q
        self.status.set("Building demo 2-mic mix ...")

        def job():
            try:
                nz = os.path.join(HERE, "drone_noise_1.wav")
                sp = os.path.join(HERE, "clean_speech_1.wav")
                if not (os.path.isfile(nz) and os.path.isfile(sp)):
                    raise FileNotFoundError(
                        "drone_noise_1.wav / clean_speech_1.wav not found "
                        "next to the app.")
                noise, _ = dsp_pipeline.load_wav(nz, self.fs)
                speech, _ = dsp_pipeline.load_wav(sp, self.fs)
                n = min(len(noise), len(speech))
                noise, speech = noise[:n], speech[:n]
                main, ref = dsp_pipeline.simulate_two_mics(speech, noise,
                                                           fs=self.fs)
                desc = (f"demo 2-mic ({n/self.fs:.1f}s, speech_gain=0.6, "
                        f"clean ref kept for metrics)")
                q.put(("loaded", main, ref, speech, desc))
            except Exception as ex:
                q.put(("error", str(ex)))
        self.worker = threading.Thread(target=job, daemon=True)
        self.worker.start()

    def on_run(self):
        if self._busy():
            messagebox.showwarning("Busy", "A task is already running.")
            return
        if self.main is None:
            messagebox.showwarning("No input",
                                   "Capture from ESP32, load a WAV, or use "
                                   "Demo 2-mic first.")
            return
        try:
            taps = int(self.e_taps.get())
            mu = float(self.e_mu.get())
            notch = tuple(int(x) for x in self.e_notch.get().split(","))
            vad_factor = float(self.e_vad.get())
            gain_db = float(self.e_gain.get())
            assert taps > 0 and mu > 0 and len(notch) >= 1
            assert vad_factor > 0
            assert -40.0 <= gain_db <= 40.0
        except (ValueError, AssertionError):
            messagebox.showerror(
                "Input",
                "Check NLMS taps / mu / notch Hz / VAD factor / gain dB.")
            return
        if self.ref is None and self.v_nlms.get():
            messagebox.showinfo(
                "Single-mic mode",
                "No reference mic present: NLMS will be skipped and the "
                "notch + post-filter + AI chain will run on the main mic.")
        opts = dict(use_nlms=self.v_nlms.get(), filter_length=taps, mu=mu,
                    notch_freqs=notch,
                    notch_qs=tuple(60 if f < 2000 else 40 for f in notch),
                    postfilter=self.v_post.get(), vad_factor=vad_factor,
                    input_gain_db=gain_db,
                    use_ai=self.v_ai.get(), ai_prefer=self.cb_ai.get())
        main, ref, clean = self.main, self.ref, self.clean_ref
        q = self.msg_q
        self.prog["value"] = 0
        self.ind_ai.set("●  PROCESSING", "warn")
        self.status.set("Running notch + NLMS + AI ...")

        def job():
            try:
                def prog(label, frac):
                    w = {"NLMS": (0.0, 0.6), "Notch": (0.6, 0.7),
                         "Post-filter": (0.7, 0.8)}.get(label, (0.8, 0.9))
                    q.put(("progress", w[0] + frac * (w[1] - w[0])))
                    q.put(("status", f"{label} ... {frac*100:.0f}%"))
                res = dsp_pipeline.run_full_pipeline(
                    main, ref, fs=self.fs, progress_cb=prog, **{
                        k: v for k, v in opts.items()
                        if k in ("use_nlms", "filter_length", "mu",
                                 "notch_freqs", "notch_qs", "postfilter",
                                 "vad_factor", "input_gain_db")})
                stages = res["stages"]
                ai_info = "AI disabled by user."
                if opts["use_ai"]:
                    q.put(("status", "AI post-filter ..."))
                    ai_out, ai_info = ai_postfilter.enhance_with_ai(
                        stages["dsp_out"], self.fs,
                        prefer=opts["ai_prefer"])
                    stages["ai_out"] = np.asarray(ai_out, dtype=np.float64)
                    q.put(("progress", 0.92))
                res["ai_info"] = ai_info
                res["opts"] = opts
                res["clean_ref"] = clean
                self._save_session(stages, res)
                q.put(("progress", 1.0))
                q.put(("finished", res))
            except Exception as ex:
                import traceback
                traceback.print_exc()
                q.put(("error", f"Pipeline failed: {ex}"))
        self.worker = threading.Thread(target=job, daemon=True)
        self.worker.start()

    # -- session save (unchanged logic) ----------------------------------------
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
            "02_fft_comparison": app_plots.fig_fft_comparison(stages,
                                                              self.fs),
            "03_spectrogram_noisy": app_plots.fig_spectrogram(
                stages["noisy"], self.fs, "Spectrogram - noisy input"),
            "04_spectrogram_final": app_plots.fig_spectrogram(
                stages.get("ai_out", stages["dsp_out"]), self.fs,
                "Spectrogram - final output"),
            "05_vad_mask": app_plots.fig_vad_mask(stages["noisy"],
                                                  res["vad_mask"], self.fs),
        }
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
        self.stage_files = files
        self.session_dir = sdir

    @staticmethod
    def _rms_db(sig):
        return float(20 * np.log10(float(np.sqrt(np.mean(
            np.asarray(sig) ** 2))) + 1e-12))

    def _compute_metrics(self, stages, clean):
        out = {"seg_snr_db": {}, "full": {}, "level_db": {}}
        for key, sig in stages.items():
            out["level_db"][key] = round(self._rms_db(sig), 2)
        if clean is not None:
            for key, sig in stages.items():
                try:
                    m = dsp_pipeline.compute_metrics(clean, sig, self.fs)
                    out["full"][key] = {
                        k: (round(v, 3) if isinstance(v, float) else v)
                        for k, v in m.items()}
                    if isinstance(m.get("seg_snr_db"), float):
                        out["seg_snr_db"][key] = round(m["seg_snr_db"], 2)
                except Exception:
                    pass
        return out

    # -- finished: populate tabs -------------------------------------------------
    def _on_finished(self, res):
        self.results = res
        m = res["metrics"]
        for key in self.stage_rows:
            self._set_row_state(key, key in self.stage_files)
            if key in m["level_db"]:
                self.stage_levels[key].set(f"{m['level_db'][key]:.1f} dBFS")
        final_key = "ai_out" if "ai_out" in m["level_db"] else "dsp_out"
        reduction = (m["level_db"].get("noisy", 0.0)
                     - m["level_db"].get(final_key, 0.0))
        self.card_reduction.set(f"{reduction:.1f}")
        if m["seg_snr_db"] and final_key in m["seg_snr_db"]:
            self.card_segsnr.set(f"{m['seg_snr_db'][final_key]:.1f}")
        else:
            self.card_segsnr.set("--")
        stoi = (m["full"].get(final_key, {}) or {}).get("stoi")
        self.card_stoi.set(f"{stoi:.3f}" if isinstance(stoi, float)
                           else "--")
        self.card_session.set(os.path.basename(self.session_dir or "none"))
        if "bypassed" in res["ai_info"]:
            self.ind_ai.set("●  AI BYPASS", "warn")
        else:
            self.ind_ai.set("●  AI DONE", "ok")
        # graphs tab
        for child in self.tab_graphs.winfo_children():
            child.destroy()
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        outer = ttk.Frame(self.tab_graphs, style="App.TFrame")
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(0, weight=1)
        canvas = tk.Canvas(outer, background=ui_theme.BG,
                           highlightthickness=0)
        scroll = ttk.Scrollbar(outer, orient="vertical",
                               command=canvas.yview)
        inner = ttk.Frame(canvas, style="App.TFrame")
        inner.bind("<Configure>",
                   lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        canvas.create_window((0, 0), window=inner, anchor="nw")
        canvas.configure(yscrollcommand=scroll.set)
        canvas.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        for name, fig in res["figs"].items():
            ttk.Label(inner, text=name.replace("_", " "),
                      style="App.TLabel",
                      font=(self.font, 9, "bold")).pack(anchor="w", padx=8,
                                                        pady=(8, 0))
            FigureCanvasTkAgg(fig, master=inner).get_tk_widget().pack(
                fill="x", padx=8, pady=4)
        # metrics text
        self.txt.delete("1.0", "end")
        self.txt.insert("end", f"source: {self.source_desc}\n")
        self.txt.insert("end", f"session: {self.session_dir}\n\n")
        self.txt.insert("end", "-- pipeline --\n" + "\n".join(res["notes"])
                        + "\n" + res["ai_info"] + "\n\n")
        if m["seg_snr_db"]:
            self.txt.insert("end", "-- seg-SNR (dB) --\n")
            for k, v in m["seg_snr_db"].items():
                self.txt.insert("end", f"  {k:10s} {v:.2f}\n")
            self.txt.insert("end", "\n-- full metrics --\n"
                            + json.dumps(m["full"], indent=1) + "\n")
        else:
            self.txt.insert(
                "end", "-- levels dBFS (no clean reference; lower "
                       "output = more noise removed) --\n")
            for k, v in m["level_db"].items():
                self.txt.insert("end", f"  {k:10s} {v:.2f}\n")
        self.status.set(f"Done. Session saved: {self.session_dir}")
        self.nb.select(self.tab_stages)
        messagebox.showinfo("Pipeline done",
                            f"Session saved to:\n{self.session_dir}")

    def _set_row_state(self, key, on):
        bp, bs = self.stage_rows[key]
        bp["state"] = "normal" if on else "disabled"
        bs["state"] = "normal" if on else "disabled"

    # -- playback (unchanged) ------------------------------------------------------
    def on_play(self, key):
        path = self.stage_files.get(key)
        if not path:
            return
        self.on_stop()
        if HAVE_WINSOUND:
            winsound.PlaySound(path, winsound.SND_FILENAME
                               | winsound.SND_ASYNC)
            self.status.set(f"Playing: {os.path.basename(path)}")
        else:
            try:
                import sounddevice as sd
                import soundfile as sf
                data, fs = sf.read(path, dtype="float32")
                sd.play(data, fs)
                self.status.set(f"Playing: {os.path.basename(path)}")
            except Exception as ex:
                messagebox.showerror("Playback",
                                     f"No audio backend: {ex}\n"
                                     f"File saved at {path}")

    def on_stop(self):
        if HAVE_WINSOUND:
            try:
                winsound.PlaySound(None, winsound.SND_PURGE)
            except RuntimeError:
                pass
        else:
            try:
                import sounddevice as sd
                sd.stop()
            except Exception:
                pass

    def on_save_stage(self, key):
        src = self.stage_files.get(key)
        if not src:
            return
        dst = filedialog.asksaveasfilename(
            defaultextension=".wav", initialfile=f"{key}.wav",
            filetypes=[("WAV audio", "*.wav")])
        if dst:
            shutil.copyfile(src, dst)
            self.status.set(f"Saved {key} -> {dst}")

    def on_open_folder(self):
        if self.session_dir and os.path.isdir(self.session_dir):
            os.startfile(self.session_dir)  # Windows
        else:
            messagebox.showinfo("Sessions", "No session saved yet - run the "
                                            "pipeline first.")


def main():
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
