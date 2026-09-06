"""Shared dark GCS theme + reusable widgets for the Drone Audio app.

Standard tkinter/ttk only. All backend logic lives elsewhere; this module
is pure presentation. Import and call `apply_theme(root)` once, then use
the component classes.
"""

import tkinter as tk
from tkinter import ttk
import tkinter.font as tkfont

# -- palette (dark drone-GCS) -------------------------------------------------
BG          = "#0B1220"   # app background: very dark navy
PANEL       = "#111A2C"   # panels / sidebar
CARD        = "#16213A"   # cards
BORDER      = "#26334D"   # panel borders
ACCENT      = "#22D3EE"   # cyan primary accent
ACCENT_DIM  = "#0E7490"
TEXT        = "#F1F5F9"   # white-ish
MUTED       = "#8B98AD"   # secondary text
OK          = "#34D399"   # green
WARN        = "#FBBF24"   # amber
ERR         = "#F87171"   # red
FIELD_BG    = "#0B1220"
ROW_HOVER   = "#1B2742"

TITLE_SIZE, H2_SIZE, CARD_VAL_SIZE = 13, 10, 18


def pick_font(root):
    """First available modern UI font, with safe fallbacks."""
    try:
        fams = set(tkfont.families(root))
    except Exception:
        fams = set()
    for cand in ("Segoe UI", "Inter", "Roboto", "Helvetica", "Arial"):
        if cand in fams:
            return cand
    return "TkDefaultFont"


def apply_theme(root):
    """Configure ttk styles for the whole app. Idempotent."""
    font = pick_font(root)
    root.option_add("*Font", (font, 9))
    st = ttk.Style(root)
    try:
        st.theme_use("clam")
    except tk.TclError:
        pass

    st.configure("App.TFrame", background=BG)
    st.configure("Panel.TFrame", background=PANEL)
    st.configure("Card.TFrame", background=CARD, relief="flat",
                 borderwidth=1)
    st.configure("App.TLabel", background=BG, foreground=TEXT)
    st.configure("Panel.TLabel", background=PANEL, foreground=TEXT)
    st.configure("Card.TLabel", background=CARD, foreground=TEXT)
    st.configure("Muted.TLabel", foreground=MUTED)
    st.configure("Panel.Muted.TLabel", background=PANEL, foreground=MUTED)
    st.configure("Card.Muted.TLabel", background=CARD, foreground=MUTED)
    st.configure("Title.TLabel", background=BG, foreground=TEXT,
                 font=(font, TITLE_SIZE, "bold"))
    st.configure("H2.TLabel", background=PANEL, foreground=ACCENT,
                 font=(font, H2_SIZE, "bold"))
    st.configure("CardVal.TLabel", background=CARD, foreground=TEXT,
                 font=(font, CARD_VAL_SIZE, "bold"))
    st.configure("CardKey.TLabel", background=CARD, foreground=MUTED,
                 font=(font, 8, "bold"))

    st.configure("TButton", padding=(10, 6), background="#1B2742",
                 foreground=TEXT, borderwidth=1, relief="flat")
    st.map("TButton",
           background=[("active", ROW_HOVER), ("disabled", "#141C30")],
           foreground=[("disabled", "#5B6B85")])
    st.configure("Accent.TButton", background=ACCENT, foreground="#06202A",
                 font=(font, 10, "bold"), padding=(10, 9))
    st.map("Accent.TButton", background=[("active", "#67E8F9"),
                                         ("disabled", "#164E63")],
           foreground=[("disabled", "#A5F3FC")])
    st.configure("Danger.TButton", foreground=ERR)
    st.map("Danger.TButton",
           background=[("active", "#3A1620")],
           foreground=[("active", ERR)])

    st.configure("TEntry", fieldbackground=FIELD_BG, foreground=TEXT,
                 insertcolor=TEXT, borderwidth=1, relief="flat", padding=5)
    st.configure("TCombobox", fieldbackground=FIELD_BG, foreground=TEXT,
                 arrowcolor=ACCENT, padding=4)
    st.map("TCombobox", fieldbackground=[("readonly", FIELD_BG)],
           foreground=[("readonly", TEXT)])
    st.configure("TCheckbutton", background=PANEL, foreground=TEXT)
    st.configure("TRadiobutton", background=PANEL, foreground=TEXT)
    st.configure("Horizontal.TProgressbar", background=ACCENT,
                 troughcolor="#141C30", borderwidth=0)
    st.configure("TNotebook", background=BG, borderwidth=0)
    st.configure("TNotebook.Tab", background=PANEL, foreground=MUTED,
                 padding=(14, 6))
    st.map("TNotebook.Tab",
           background=[("selected", CARD)],
           foreground=[("selected", ACCENT)])
    st.configure("TLabelframe", background=PANEL, foreground=MUTED)
    st.configure("TLabelframe.Label", background=PANEL, foreground=ACCENT,
                 font=(font, 9, "bold"))
    st.configure("TScrollbar", background=PANEL, troughcolor=BG,
                 borderwidth=0)
    return font

# -- reusable components -------------------------------------------------------


class StatusIndicator(ttk.Frame):
    """Dot + text status pill. Use color AND text, never color alone."""
    STATES = {"off": ("#5B6B85", None), "ok": (OK, None),
              "warn": (WARN, None), "err": (ERR, None),
              "info": (ACCENT, None)}

    def __init__(self, parent, label, state="off", **kw):
        kw.setdefault("style", "Panel.TFrame")
        super().__init__(parent, **kw)
        self._color = tk.StringVar()
        self.dot = tk.Canvas(self, width=12, height=12, highlightthickness=0,
                             background=PANEL)
        self.dot.pack(side="left", padx=(6, 2), pady=4)
        self._text = tk.StringVar(value=label)
        ttk.Label(self, textvariable=self._text,
                  style="Panel.TLabel").pack(side="left", padx=(2, 8),
                                             pady=4)
        self.set(label, state)

    def set(self, label, state="off"):
        color, _ = self.STATES.get(state, self.STATES["off"])
        self._text.set(label)
        self.dot.delete("all")
        self.dot.configure(background=PANEL)
        self.dot.create_oval(2, 2, 10, 10, fill=color, outline=color)


class TelemetryCard(ttk.Frame):
    """Big-value telemetry card: KEY label + large value + unit."""

    def __init__(self, parent, key, value="--", unit="", width=16, **kw):
        kw.setdefault("style", "Card.TFrame")
        super().__init__(parent, padding=10, **kw)
        ttk.Label(self, text=key, style="CardKey.TLabel").pack(anchor="w")
        row = ttk.Frame(self, style="Card.TFrame")
        row.pack(anchor="w", fill="x")
        self._val = tk.StringVar(value=value)
        ttk.Label(row, textvariable=self._val,
                  style="CardVal.TLabel").pack(side="left")
        if unit:
            ttk.Label(row, text=" " + unit,
                      style="Card.Muted.TLabel").pack(side="left", anchor="s",
                                                      pady=(0, 3))

    def set(self, value):
        self._val.set(value)


class SectionPanel(ttk.LabelFrame):
    """Sidebar section with consistent padding."""

    def __init__(self, parent, title, **kw):
        super().__init__(parent, text="  " + title.upper() + "  ", padding=8,
                         **kw)
        self.columnconfigure(0, weight=1)
