"""Dark drone-GCS theme for the Qt app (QSS + reusable widgets).

Presentation only — no backend logic. Usage:
    import qt_theme
    qt_theme.apply_theme(app)
    pill = qt_theme.StatusPill("LINK DOWN", "off")
"""

BG = "#0B1220"
PANEL = "#111A2C"
CARD = "#16213A"
BORDER = "#26334D"
ACCENT = "#22D3EE"
TEXT = "#F1F5F9"
MUTED = "#8B98AD"
OK = "#34D399"
WARN = "#FBBF24"
ERR = "#F87171"

QSS = f"""
QMainWindow, QWidget#AppRoot {{ background: {BG}; }}
QWidget {{ color: {TEXT}; font-family: "Segoe UI", "Inter", sans-serif;
           font-size: 9pt; }}
QGroupBox {{ border: 1px solid {BORDER}; border-radius: 6px;
             margin-top: 14px; background: {PANEL}; font-weight: bold; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 10px; padding: 0 4px;
                    color: {ACCENT}; }}
QLabel#Title {{ font-size: 14pt; font-weight: bold; }}
QLabel#Muted {{ color: {MUTED}; }}
QLabel#CardKey {{ color: {MUTED}; font-size: 8pt; font-weight: bold; }}
QLabel#CardVal {{ font-size: 18pt; font-weight: bold; }}
QPushButton {{ background: #1B2742; border: 1px solid {BORDER};
               border-radius: 6px; padding: 7px 12px; }}
QPushButton:hover {{ background: #24334F; }}
QPushButton:disabled {{ color: #5B6B85; background: #141C30; }}
QPushButton#Accent {{ background: {ACCENT}; color: #06202A;
                     font-weight: bold; font-size: 10pt; padding: 10px; }}
QPushButton#Accent:hover {{ background: #67E8F9; }}
QPushButton#Danger {{ color: {ERR}; }}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: {BG}; border: 1px solid {BORDER}; border-radius: 4px;
    padding: 5px; selection-background-color: {ACCENT}; }}
QComboBox QAbstractItemView {{ background: {PANEL}; }}
QTabWidget::pane {{ border: 1px solid {BORDER}; background: {BG}; }}
QTabBar::tab {{ background: {PANEL}; color: {MUTED}; padding: 8px 16px;
                border-top-left-radius: 6px; border-top-right-radius: 6px; }}
QTabBar::tab:selected {{ background: {CARD}; color: {ACCENT}; }}
QProgressBar {{ border: 1px solid {BORDER}; border-radius: 4px;
                background: #141C30; text-align: center; }}
QProgressBar::chunk {{ background: {ACCENT}; border-radius: 3px; }}
QTableWidget {{ background: {CARD}; alternate-background-color: {PANEL};
                gridline-color: {BORDER}; }}
QHeaderView::section {{ background: {PANEL}; padding: 4px; }}
QTextEdit {{ background: {CARD}; border: 1px solid {BORDER};
             font-family: Consolas, monospace; }}
QScrollBar:vertical {{ background: {BG}; width: 12px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 5px;
                               min-height: 30px; }}
QCheckBox, QRadioButton {{ spacing: 6px; }}
"""


def apply_theme(app):
    app.setStyleSheet(QSS)


def pill_style(color):
    return (f"border: 1px solid {BORDER}; border-radius: 10px; "
            f"padding: 4px 10px; background: {PANEL}; color: {color}; "
            f"font-weight: bold;")


class StatusPill:
    """Wraps a QLabel acting as a color+text status pill."""
    COLORS = {"off": MUTED, "ok": OK, "warn": WARN, "err": ERR,
              "info": ACCENT}

    def __init__(self, label_widget, text="--", state="off"):
        self.lbl = label_widget
        self.set(text, state)

    def set(self, text, state="off"):
        color = self.COLORS.get(state, MUTED)
        self.lbl.setText(f"\u25cf  {text}")
        self.lbl.setStyleSheet(pill_style(color))
