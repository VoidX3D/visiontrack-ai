"""Visual language for VisionTrack AI: palette, global QSS, icons, fonts.

The look is a dark graphite "monitoring console": neutral surfaces, a single
cyan accent, restrained borders and Lato typography. Everything here is
offline and deterministic (icons are painted with QPainter, no icon packs).
"""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontDatabase,
    QIcon,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPalette,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import QApplication, QWidget

from .config import PROJECT_ROOT

log = logging.getLogger("visiontrack.theme")

# --------------------------------------------------------------------------
# Palette
# --------------------------------------------------------------------------
BG_ROOT = "#090D13"
BG_DEEP = "#06090E"
BG_PANEL = "#0E141D"
BG_BAR = "#0B1119"
CARD = "#121A25"
CARD_HOVER = "#172231"
INSET = "#0C131C"
ELEVATED = "#1A2635"
BORDER = "#223044"
BORDER_SOFT = "#182331"
BORDER_STRONG = "#2D4058"

TEXT = "#E9EFF7"
TEXT_SOFT = "#B9C6D6"
MUTED = "#7E8FA4"
FAINT = "#5A6B80"

ACCENT = "#22D3EE"
ACCENT_BRIGHT = "#67E8F9"
ACCENT_DEEP = "#0E7490"
ACCENT_SOFT = "rgba(34, 211, 238, 0.13)"
ACCENT_BORDER = "rgba(34, 211, 238, 0.55)"

SUCCESS = "#34D399"
WARN = "#FBBF24"
DANGER = "#F87171"
REC = "#FB4D64"
VIOLET = "#A78BFA"

SKY = "#38BDF8"
AMBER = "#F59E0B"

FONT_DIRS = (
    Path("/usr/share/fonts/truetype/lato"),
    PROJECT_ROOT / "assets" / "fonts",
)

ASSET_DIR = PROJECT_ROOT / "config" / "ui_assets"


# --------------------------------------------------------------------------
# Fonts
# --------------------------------------------------------------------------
def load_fonts() -> str:
    """Register Lato (if present) and return the UI family name."""
    families: set[str] = set()
    loaded_any = False
    for directory in FONT_DIRS:
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.ttf")):
            fid = QFontDatabase.addApplicationFont(str(path))
            if fid != -1:
                loaded_any = True
                families.update(QFontDatabase.applicationFontFamilies(fid))
    for candidate in ("Lato",):
        if candidate in families:
            return candidate
    if loaded_any and families:
        return sorted(families)[0]
    log.warning("Lato fonts not found; falling back to system sans-serif")
    return "Sans Serif"


def ui_font(size: float = 10.0, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    f = QFont("Lato")
    f.setPointSizeF(size)
    f.setWeight(weight)
    f.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return f


# --------------------------------------------------------------------------
# QSS assets (checkbox tick, combo arrows)
# --------------------------------------------------------------------------
def _paint_check(path: Path, size: int, color: str) -> None:
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color), max(1.6, size * 0.13))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    path_ = QPainterPath()
    path_.moveTo(size * 0.22, size * 0.52)
    path_.lineTo(size * 0.43, size * 0.72)
    path_.lineTo(size * 0.79, size * 0.29)
    p.drawPath(path_)
    p.end()
    pm.save(str(path))


def _paint_chevron(path: Path, size: int, color: str, up: bool) -> None:
    pm = QPixmap(size, size)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    pen = QPen(QColor(color), max(1.5, size * 0.14))
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    p.setPen(pen)
    poly = QPainterPath()
    w = size
    if up:
        poly.moveTo(w * 0.24, w * 0.64)
        poly.lineTo(w * 0.5, w * 0.36)
        poly.lineTo(w * 0.76, w * 0.64)
    else:
        poly.moveTo(w * 0.24, w * 0.38)
        poly.lineTo(w * 0.5, w * 0.64)
        poly.lineTo(w * 0.76, w * 0.38)
    p.drawPath(poly)
    p.end()
    pm.save(str(path))


def ensure_assets() -> dict[str, str]:
    """Generate tiny PNGs used by the stylesheet. Returns name -> path."""
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    specs = {
        "check": ("check.png", lambda p, s: _paint_check(p, s, "#04151C")),
        "check_2x": ("check@2x.png", lambda p, s: _paint_check(p, s, "#04151C")),
        "chevron_down": (
            "chevron-down.png",
            lambda p, s: _paint_chevron(p, s, MUTED, False),
        ),
        "chevron_down_2x": (
            "chevron-down@2x.png",
            lambda p, s: _paint_chevron(p, s, MUTED, False),
        ),
        "chevron_up": (
            "chevron-up.png",
            lambda p, s: _paint_chevron(p, s, MUTED, True),
        ),
        "chevron_up_2x": (
            "chevron-up@2x.png",
            lambda p, s: _paint_chevron(p, s, MUTED, True),
        ),
        "check_light": ("check-light.png", lambda p, s: _paint_check(p, s, "#DFF9FF")),
        "check_light_2x": (
            "check-light@2x.png",
            lambda p, s: _paint_check(p, s, "#DFF9FF"),
        ),
    }
    sizes = {"check": 14, "chevron_down": 12, "chevron_up": 12, "check_light": 12}
    out: dict[str, str] = {}
    for key, (name, painter) in specs.items():
        base = key.replace("_2x", "")
        size = sizes[base] * (2 if key.endswith("_2x") else 1)
        target = ASSET_DIR / name
        try:
            painter(target, size)
            out[key] = target.as_posix()
        except Exception as exc:  # pragma: no cover - asset generation is best-effort
            log.warning("Could not create UI asset %s: %s", name, exc)
    return out


def _qss(assets: dict[str, str]) -> str:
    check = assets.get("check", "")
    chev_down = assets.get("chevron_down", "")
    chev_up = assets.get("chevron_up", "")
    return f"""
/* ---------- base ---------- */
QWidget {{
    color: {TEXT};
    font-family: "Lato", "Noto Sans", sans-serif;
    font-size: 10.5pt;
    selection-background-color: {ACCENT_DEEP};
    selection-color: #F0FDFF;
}}
QMainWindow, QDialog {{ background: {BG_ROOT}; }}
QToolTip {{
    background: {ELEVATED};
    color: {TEXT};
    border: 1px solid {BORDER_STRONG};
    border-radius: 6px;
    padding: 5px 8px;
    font-size: 9.5pt;
}}
QWidget:focus {{ outline: none; }}

/* ---------- structural frames ---------- */
#TopBar {{ background: {BG_BAR}; border-bottom: 1px solid {BORDER_SOFT}; }}
#BottomBar {{ background: {BG_BAR}; border-top: 1px solid {BORDER_SOFT}; }}
#Sidebar {{ background: {BG_PANEL}; border-left: 1px solid {BORDER_SOFT}; }}
#Rail {{ background: {BG_PANEL}; border-left: 1px solid {BORDER_SOFT}; }}
#ExpoStrip {{ background: {BG_BAR}; border-top: 1px solid {BORDER_SOFT}; }}
#SidebarScroll {{ background: transparent; border: none; }}
QFrame[variant="card"] {{
    background: {CARD};
    border: 1px solid {BORDER_SOFT};
    border-radius: 10px;
}}
QFrame[variant="inset"] {{
    background: {INSET};
    border: 1px solid {BORDER_SOFT};
    border-radius: 8px;
}}
QFrame[variant="divider"] {{ background: {BORDER_SOFT}; max-width: 1px; min-width: 1px; }}
QFrame[variant="hdivider"] {{ background: {BORDER_SOFT}; max-height: 1px; min-height: 1px; }}

/* ---------- labels ---------- */
QLabel {{ background: transparent; }}
QLabel[role="brand"] {{ font-size: 15pt; font-weight: 800; color: #F5F9FD; }}
QLabel[role="brandSub"] {{ font-size: 7.5pt; font-weight: 700; color: {MUTED}; }}
QLabel[role="section"] {{ font-size: 8pt; font-weight: 800; color: {MUTED}; }}
QLabel[role="cardTitle"] {{ font-size: 10pt; font-weight: 700; color: {TEXT}; }}
QLabel[role="cardSub"] {{ font-size: 8.5pt; color: {MUTED}; }}
QLabel[role="tileTitle"] {{ font-size: 8pt; font-weight: 700; color: {MUTED}; }}
QLabel[role="tileValue"] {{ font-size: 19pt; font-weight: 800; color: #F4F8FC; }}
QLabel[role="tileSub"] {{ font-size: 8.5pt; color: {MUTED}; }}
QLabel[role="muted"] {{ color: {MUTED}; }}
QLabel[role="soft"] {{ color: {TEXT_SOFT}; }}
QLabel[role="hint"] {{ color: {MUTED}; font-size: 9pt; }}
QLabel[role="error"] {{ color: {DANGER}; font-size: 9.5pt; }}
QLabel[role="fieldLabel"] {{ color: {TEXT_SOFT}; font-weight: 600; }}
QLabel[role="pageTitle"] {{ font-size: 15pt; font-weight: 800; color: #F5F9FD; }}
QLabel[role="pageSub"] {{ font-size: 9.5pt; color: {MUTED}; }}
QLabel[role="value"] {{ color: {TEXT}; font-weight: 600; }}
QLabel[role="expoMetric"] {{ font-size: 11pt; font-weight: 700; color: {TEXT}; }}
QLabel[role="expoExplain"] {{ font-size: 9.5pt; color: {TEXT_SOFT}; }}

/* ---------- status chips ---------- */
QFrame[variant="chip"] {{
    background: {CARD};
    border: 1px solid {BORDER_SOFT};
    border-radius: 13px;
}}
QFrame[variant="chip"] QLabel {{ font-size: 9pt; font-weight: 600; color: {TEXT_SOFT}; }}

/* ---------- buttons ---------- */
QPushButton {{
    background: {CARD};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 8px;
    padding: 7px 13px;
    font-weight: 600;
    font-size: 9.5pt;
    min-height: 18px;
}}
QPushButton:hover {{ background: {CARD_HOVER}; border-color: {BORDER_STRONG}; }}
QPushButton:pressed {{ background: {ELEVATED}; }}
QPushButton:focus {{ border-color: {ACCENT_DEEP}; }}
QPushButton:disabled {{ color: {FAINT}; background: {INSET}; border-color: {BORDER_SOFT}; }}

QPushButton[variant="primary"] {{
    background: {ACCENT};
    color: #04151C;
    border: 1px solid {ACCENT};
    font-weight: 800;
}}
QPushButton[variant="primary"]:hover {{ background: {ACCENT_BRIGHT}; border-color: {ACCENT_BRIGHT}; }}
QPushButton[variant="primary"]:pressed {{ background: {ACCENT_DEEP}; border-color: {ACCENT_DEEP}; color: #ECFEFF; }}
QPushButton[variant="primary"]:disabled {{ background: #15303A; color: #57707C; border-color: #15303A; }}

QPushButton[variant="ghost"] {{ background: transparent; border: 1px solid transparent; color: {TEXT_SOFT}; }}
QPushButton[variant="ghost"]:hover {{ background: {CARD}; border-color: {BORDER_SOFT}; color: {TEXT}; }}
QPushButton[variant="ghost"]:pressed {{ background: {ELEVATED}; }}
QPushButton[variant="ghost"]:disabled {{ background: transparent; color: {FAINT}; border-color: transparent; }}

QPushButton[variant="outline"] {{ background: transparent; border: 1px solid {BORDER}; color: {TEXT_SOFT}; }}
QPushButton[variant="outline"]:hover {{ background: {CARD}; border-color: {BORDER_STRONG}; color: {TEXT}; }}

QPushButton[variant="danger"] {{
    background: rgba(248, 113, 113, 0.14);
    color: #FCA5A5;
    border: 1px solid rgba(248, 113, 113, 0.42);
}}
QPushButton[variant="danger"]:hover {{ background: rgba(248, 113, 113, 0.24); border-color: {DANGER}; color: #FEE2E2; }}

QPushButton[variant="rec"] {{
    background: rgba(251, 77, 100, 0.14);
    color: #FDA4AF;
    border: 1px solid rgba(251, 77, 100, 0.50);
    font-weight: 800;
}}
QPushButton[variant="rec"]:hover {{ background: rgba(251, 77, 100, 0.26); border-color: {REC}; color: #FFE4E8; }}
QPushButton[variant="rec"]:disabled {{ background: {INSET}; color: {FAINT}; border-color: {BORDER_SOFT}; }}

QPushButton[variant="chip"] {{
    background: transparent;
    color: {MUTED};
    border: 1px solid {BORDER_SOFT};
    border-radius: 8px;
    padding: 6px 10px;
    font-weight: 600;
    font-size: 9pt;
}}
QPushButton[variant="chip"]:hover {{ color: {TEXT}; border-color: {BORDER}; background: {CARD}; }}
QPushButton[variant="chip"]:checked {{
    background: {ACCENT_SOFT};
    color: {ACCENT};
    border: 1px solid {ACCENT_BORDER};
}}
QPushButton[variant="chip"]:disabled {{ color: {FAINT}; border-color: {BORDER_SOFT}; }}

QPushButton[variant="icon"] {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 8px;
    padding: 0px;
    min-height: 0px;
}}
QPushButton[variant="icon"]:hover {{ background: {CARD}; border-color: {BORDER_SOFT}; }}
QPushButton[variant="icon"]:pressed {{ background: {ELEVATED}; }}

QPushButton[variant="segment"] {{
    background: transparent;
    color: {MUTED};
    border: none;
    border-radius: 7px;
    padding: 5px 12px;
    font-weight: 700;
    font-size: 9pt;
}}
QPushButton[variant="segment"]:hover {{ color: {TEXT}; }}
QPushButton[variant="segment"]:checked {{ background: {ELEVATED}; color: {ACCENT}; }}

QPushButton[variant="link"] {{
    background: transparent; border: none; color: {ACCENT}; padding: 2px 4px; font-weight: 600;
}}
QPushButton[variant="link"]:hover {{ color: {ACCENT_BRIGHT}; }}

QFrame#SegmentBox {{
    background: {INSET};
    border: 1px solid {BORDER_SOFT};
    border-radius: 9px;
}}

/* ---------- inputs ---------- */
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background: {INSET};
    color: {TEXT};
    border: 1px solid {BORDER};
    border-radius: 7px;
    padding: 6px 9px;
    min-height: 20px;
    selection-background-color: {ACCENT_DEEP};
}}
QLineEdit:hover, QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {BORDER_STRONG}; }}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border-color: {ACCENT_DEEP}; }}
QLineEdit:disabled, QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    color: {FAINT}; background: {BG_PANEL}; border-color: {BORDER_SOFT};
}}
QLineEdit[readOnly="true"] {{ color: {TEXT_SOFT}; }}

QComboBox {{ padding-right: 26px; }}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: center right;
    width: 24px;
    border: none;
    background: transparent;
}}
QComboBox::down-arrow {{ image: url({chev_down}); width: 12px; height: 12px; }}
QComboBox QAbstractItemView {{
    background: {ELEVATED};
    color: {TEXT};
    border: 1px solid {BORDER_STRONG};
    border-radius: 8px;
    padding: 4px;
    outline: none;
    selection-background-color: {ACCENT_SOFT};
    selection-color: {ACCENT};
}}
QComboBox QAbstractItemView::item {{ min-height: 26px; padding: 3px 8px; border-radius: 5px; }}

QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-origin: border; subcontrol-position: top right;
    width: 18px; border: none; border-top-right-radius: 7px; background: transparent; margin-top: 3px;
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border; subcontrol-position: bottom right;
    width: 18px; border: none; border-bottom-right-radius: 7px; background: transparent; margin-bottom: 3px;
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{ background: {CARD_HOVER}; }}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{ image: url({chev_up}); width: 10px; height: 10px; }}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{ image: url({chev_down}); width: 10px; height: 10px; }}

QCheckBox {{ spacing: 8px; color: {TEXT_SOFT}; }}
QCheckBox::indicator {{
    width: 17px; height: 17px;
    border: 1px solid {BORDER_STRONG};
    border-radius: 5px;
    background: {INSET};
}}
QCheckBox::indicator:hover {{ border-color: {ACCENT_DEEP}; background: {CARD_HOVER}; }}
QCheckBox::indicator:checked {{
    background: {ACCENT};
    border-color: {ACCENT};
    image: url({check});
}}
QCheckBox::indicator:disabled {{ background: {BG_PANEL}; border-color: {BORDER_SOFT}; }}

QSlider::groove:horizontal {{
    height: 4px; background: {BORDER}; border-radius: 2px;
}}
QSlider::sub-page:horizontal {{ background: {ACCENT_DEEP}; border-radius: 2px; }}
QSlider::handle:horizontal {{
    width: 14px; height: 14px; margin: -6px 0; border-radius: 8px;
    background: {ACCENT}; border: 2px solid {BG_ROOT};
}}
QSlider::handle:horizontal:hover {{ background: {ACCENT_BRIGHT}; }}
QSlider::handle:horizontal:disabled {{ background: {FAINT}; }}

QListWidget {{
    background: transparent; border: none; outline: none; padding: 6px;
}}
QListWidget::item {{
    color: {TEXT_SOFT};
    padding: 9px 10px;
    border-radius: 7px;
    margin: 1px 0px;
    font-weight: 600;
}}
QListWidget::item:hover {{ background: {CARD}; color: {TEXT}; }}
QListWidget::item:selected {{ background: {ACCENT_SOFT}; color: {ACCENT}; }}

QScrollArea {{ border: none; background: transparent; }}
QScrollBar:vertical {{ background: transparent; width: 9px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: {BORDER}; border-radius: 4px; min-height: 28px; }}
QScrollBar::handle:vertical:hover {{ background: {BORDER_STRONG}; }}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0px; }}
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{ background: transparent; }}
QScrollBar:horizontal {{ background: transparent; height: 9px; margin: 2px; }}
QScrollBar::handle:horizontal {{ background: {BORDER}; border-radius: 4px; min-width: 28px; }}
QScrollBar::add-line:horizontal, QScrollBar::sub-line:horizontal {{ width: 0px; }}
QScrollBar::add-page:horizontal, QScrollBar::sub-page:horizontal {{ background: transparent; }}

/* ---------- dialogs / message boxes ---------- */
QMessageBox {{ background: {BG_PANEL}; }}
QMessageBox QLabel {{ color: {TEXT}; font-size: 10.5pt; }}
QMessageBox QPushButton {{ min-width: 84px; padding: 7px 14px; }}
QTextBrowser {{ background: transparent; border: none; color: {TEXT_SOFT}; }}
#SettingsNavBox {{ background: {BG_PANEL}; border-right: 1px solid {BORDER_SOFT}; }}
#DialogHeader {{ background: {BG_PANEL}; border-bottom: 1px solid {BORDER_SOFT}; }}
#DialogFooter {{ background: {BG_PANEL}; border-top: 1px solid {BORDER_SOFT}; }}
"""


def apply_theme(app: QApplication) -> None:
    """Fusion style + dark palette + generated stylesheet + Lato font."""
    family = load_fonts()
    assets = ensure_assets()
    app.setStyle("Fusion")
    font = QFont(family)
    font.setPointSizeF(10.5)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    app.setFont(font)

    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor(BG_ROOT))
    pal.setColor(QPalette.ColorRole.WindowText, QColor(TEXT))
    pal.setColor(QPalette.ColorRole.Base, QColor(INSET))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor(CARD))
    pal.setColor(QPalette.ColorRole.Text, QColor(TEXT))
    pal.setColor(QPalette.ColorRole.Button, QColor(CARD))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor(TEXT))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor(ELEVATED))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor(TEXT))
    pal.setColor(QPalette.ColorRole.Highlight, QColor(ACCENT_DEEP))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#F0FDFF"))
    pal.setColor(QPalette.ColorRole.PlaceholderText, QColor(FAINT))
    for role in (
        QPalette.ColorRole.WindowText,
        QPalette.ColorRole.Text,
        QPalette.ColorRole.ButtonText,
    ):
        pal.setColor(QPalette.ColorGroup.Disabled, role, QColor(FAINT))
    app.setPalette(pal)
    app.setStyleSheet(_qss(assets))


# --------------------------------------------------------------------------
# Vector icons (painted, cached)
# --------------------------------------------------------------------------
@lru_cache(maxsize=256)
def _icon(name: str, color: str, size: int, disabled_color: str | None) -> QIcon:
    icon = QIcon()
    icon.addPixmap(_icon_pixmap(name, color, size), QIcon.Mode.Normal, QIcon.State.Off)
    icon.addPixmap(_icon_pixmap(name, color, size), QIcon.Mode.Active, QIcon.State.Off)
    icon.addPixmap(
        _icon_pixmap(name, color, size), QIcon.Mode.Selected, QIcon.State.Off
    )
    dcol = disabled_color or FAINT
    icon.addPixmap(_icon_pixmap(name, dcol, size), QIcon.Mode.Disabled, QIcon.State.Off)
    return icon


def _icon_pixmap(name: str, color: str, size: int) -> QPixmap:
    dpr = 2
    pm = QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.GlobalColor.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    s = size / 20.0  # icons are designed on a 20x20 grid
    p.scale(s, s)
    _draw_icon(p, name, QColor(color))
    p.end()
    return pm


def _draw_icon(p: QPainter, name: str, col: QColor) -> None:
    pen = QPen(col, 1.8)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    solid = QColor(col)

    if name == "play":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(solid)
        path = QPainterPath()
        path.moveTo(6.0, 4.2)
        path.lineTo(16.0, 10.0)
        path.lineTo(6.0, 15.8)
        path.closeSubpath()
        p.drawPath(path)
        return
    if name == "stop":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(solid)
        p.drawRoundedRect(QRectF(5.2, 5.2, 9.6, 9.6), 1.8, 1.8)
        return
    if name == "pause":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(solid)
        p.drawRoundedRect(QRectF(5.6, 4.6, 3.0, 10.8), 1.1, 1.1)
        p.drawRoundedRect(QRectF(11.4, 4.6, 3.0, 10.8), 1.1, 1.1)
        return
    if name == "record":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(solid)
        p.drawEllipse(QPointF(10, 10), 4.9, 4.9)
        return
    if name == "camera":
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        path = QPainterPath()
        path.moveTo(3.2, 6.6)
        path.lineTo(6.6, 6.6)
        path.lineTo(7.8, 4.6)
        path.lineTo(12.2, 4.6)
        path.lineTo(13.4, 6.6)
        path.lineTo(16.8, 6.6)
        path.quadTo(17.6, 6.6, 17.6, 7.6)
        path.lineTo(17.6, 14.6)
        path.quadTo(17.6, 15.6, 16.6, 15.6)
        path.lineTo(3.4, 15.6)
        path.quadTo(2.4, 15.6, 2.4, 14.6)
        path.lineTo(2.4, 7.6)
        path.quadTo(2.4, 6.6, 3.2, 6.6)
        p.drawPath(path)
        p.drawEllipse(QPointF(10, 11.0), 2.5, 2.5)
        return
    if name == "snapshot":
        p.setPen(pen)
        path = QPainterPath()
        path.moveTo(3.2, 6.6)
        path.lineTo(6.6, 6.6)
        path.lineTo(7.8, 4.6)
        path.lineTo(12.2, 4.6)
        path.lineTo(13.4, 6.6)
        path.lineTo(16.8, 6.6)
        path.quadTo(17.6, 6.6, 17.6, 7.6)
        path.lineTo(17.6, 14.6)
        path.quadTo(17.6, 15.6, 16.6, 15.6)
        path.lineTo(3.4, 15.6)
        path.quadTo(2.4, 15.6, 2.4, 14.6)
        path.lineTo(2.4, 7.6)
        path.quadTo(2.4, 6.6, 3.2, 6.6)
        p.drawPath(path)
        p.setPen(QPen(col, 1.7))
        p.setBrush(solid)
        p.drawEllipse(QPointF(10, 11.0), 2.35, 2.35)
        return
    if name == "settings":
        # modern slider controls
        p.setPen(pen)
        for y, kx in ((5.4, 12.6), (10.0, 7.2), (14.6, 13.2)):
            p.drawLine(QPointF(3.0, y), QPointF(17.0, y))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(solid)
            p.drawEllipse(QPointF(kx, y), 2.1, 2.1)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
        return
    if name == "help":
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(10, 10), 7.1, 7.1)
        f = QFont("Lato")
        f.setPixelSize(11)
        f.setBold(True)
        p.setFont(f)
        p.drawText(QRectF(0, 0.4, 20, 20), Qt.AlignmentFlag.AlignCenter, "?")
        return
    if name == "reset":
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        rect = QRectF(4.2, 4.2, 11.6, 11.6)
        p.drawArc(rect, 40 * 16, 280 * 16)
        p.setBrush(solid)
        p.setPen(Qt.PenStyle.NoPen)
        p.drawPolygon(
            QPolygonF([QPointF(12.4, 4.0), QPointF(16.3, 7.6), QPointF(11.2, 8.6)])
        )
        return
    if name == "panel":
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(2.6, 3.6, 14.8, 12.8), 2.2, 2.2)
        p.drawLine(QPointF(12.2, 3.8), QPointF(12.2, 16.2))
        return
    if name == "split":
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(QRectF(2.6, 3.6, 14.8, 12.8), 2.2, 2.2)
        p.drawLine(QPointF(10.0, 3.8), QPointF(10.0, 16.2))
        return
    if name == "close":
        p.setPen(pen)
        p.drawLine(QPointF(5.2, 5.2), QPointF(14.8, 14.8))
        p.drawLine(QPointF(14.8, 5.2), QPointF(5.2, 14.8))
        return
    if name == "check":
        p.setPen(pen)
        path = QPainterPath()
        path.moveTo(4.2, 10.4)
        path.lineTo(8.2, 14.2)
        path.lineTo(16.0, 5.8)
        p.drawPath(path)
        return
    if name in ("chevron_down", "chevron_up", "chevron_left", "chevron_right"):
        p.setPen(pen)
        path = QPainterPath()
        if name == "chevron_down":
            path.moveTo(5.0, 7.8)
            path.lineTo(10.0, 12.8)
            path.lineTo(15.0, 7.8)
        elif name == "chevron_up":
            path.moveTo(5.0, 12.2)
            path.lineTo(10.0, 7.2)
            path.lineTo(15.0, 12.2)
        elif name == "chevron_left":
            path.moveTo(12.2, 5.0)
            path.lineTo(7.2, 10.0)
            path.lineTo(12.2, 15.0)
        else:
            path.moveTo(7.8, 5.0)
            path.lineTo(12.8, 10.0)
            path.lineTo(7.8, 15.0)
        p.drawPath(path)
        return
    if name == "expand":
        p.setPen(pen)
        p.drawLine(QPointF(12.0, 4.2), QPointF(15.8, 4.2))
        p.drawLine(QPointF(15.8, 4.2), QPointF(15.8, 8.0))
        p.drawLine(QPointF(8.0, 4.2), QPointF(4.2, 4.2))
        p.drawLine(QPointF(4.2, 4.2), QPointF(4.2, 8.0))
        p.drawLine(QPointF(4.2, 12.0), QPointF(4.2, 15.8))
        p.drawLine(QPointF(4.2, 15.8), QPointF(8.0, 15.8))
        p.drawLine(QPointF(12.0, 15.8), QPointF(15.8, 15.8))
        p.drawLine(QPointF(15.8, 15.8), QPointF(15.8, 12.0))
        return
    if name == "exit_expand":
        p.setPen(pen)
        p.drawLine(QPointF(9.2, 10.8), QPointF(15.8, 4.2))
        p.drawLine(QPointF(11.2, 4.2), QPointF(15.8, 4.2))
        p.drawLine(QPointF(15.8, 4.2), QPointF(15.8, 8.8))
        p.drawLine(QPointF(4.2, 8.2), QPointF(4.2, 15.8))
        p.drawLine(QPointF(4.2, 15.8), QPointF(11.8, 15.8))
        return
    if name == "reticle":
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(QPointF(10, 10), 5.4, 5.4)
        p.drawEllipse(QPointF(10, 10), 1.4, 1.4)
        for a, b, c, d in (
            (10, 1.8, 10, 4.6),
            (10, 15.4, 10, 18.2),
            (1.8, 10, 4.6, 10),
            (15.4, 10, 18.2, 10),
        ):
            p.drawLine(QPointF(a, b), QPointF(c, d))
        return
    if name == "folder":
        p.setPen(pen)
        path = QPainterPath()
        path.moveTo(2.4, 6.0)
        path.quadTo(2.4, 4.8, 3.6, 4.8)
        path.lineTo(7.6, 4.8)
        path.lineTo(9.2, 6.6)
        path.lineTo(16.4, 6.6)
        path.quadTo(17.6, 6.6, 17.6, 7.8)
        path.lineTo(17.6, 14.8)
        path.quadTo(17.6, 16.0, 16.4, 16.0)
        path.lineTo(3.6, 16.0)
        path.quadTo(2.4, 16.0, 2.4, 14.8)
        path.closeSubpath()
        p.drawPath(path)
        return
    if name == "video":
        p.setPen(pen)
        p.drawRoundedRect(QRectF(2.6, 4.6, 15.0, 10.8), 2.2, 2.2)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(solid)
        p.drawPolygon(
            QPolygonF([QPointF(8.6, 7.4), QPointF(13.2, 10.0), QPointF(8.6, 12.6)])
        )
        return
    if name == "download":
        p.setPen(pen)
        p.drawLine(QPointF(10, 3.4), QPointF(10, 12.4))
        p.drawLine(QPointF(6.6, 9.2), QPointF(10, 12.6))
        p.drawLine(QPointF(13.4, 9.2), QPointF(10, 12.6))
        path = QPainterPath()
        path.moveTo(4.0, 12.8)
        path.lineTo(4.0, 15.6)
        path.lineTo(16.0, 15.6)
        path.lineTo(16.0, 12.8)
        p.drawPath(path)
        return
    if name == "warning":
        p.setPen(pen)
        path = QPainterPath()
        path.moveTo(10, 3.2)
        path.lineTo(17.6, 16.4)
        path.lineTo(2.4, 16.4)
        path.closeSubpath()
        p.drawPath(path)
        p.drawLine(QPointF(10, 8.0), QPointF(10, 11.8))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(solid)
        p.drawEllipse(QPointF(10, 14.0), 0.95, 0.95)
        return
    if name == "info":
        p.setPen(pen)
        p.drawEllipse(QPointF(10, 10), 7.2, 7.2)
        p.drawLine(QPointF(10, 9.2), QPointF(10, 14.0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(solid)
        p.drawEllipse(QPointF(10, 6.4), 0.95, 0.95)
        return
    if name == "dot":
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(solid)
        p.drawEllipse(QPointF(10, 10), 3.4, 3.4)
        return
    # fallback: small ring
    p.setPen(pen)
    p.drawEllipse(QPointF(10, 10), 5.0, 5.0)


def icon(
    name: str,
    color: str = TEXT_SOFT,
    size: int = 18,
    disabled_color: str | None = None,
) -> QIcon:
    """Return a cached QIcon for `name`, painted in `color`."""
    return _icon(name, color, size, disabled_color)


def with_alpha(hex_color: str, alpha: float) -> str:
    """Turn '#RRGGBB' into a rgba() string with the given alpha (0..1)."""
    c = QColor(hex_color)
    return f"rgba({c.red()}, {c.green()}, {c.blue()}, {max(0.0, min(1.0, alpha)):.3f})"


def mix(c1: str, c2: str, t: float) -> str:
    a, b = QColor(c1), QColor(c2)
    t = max(0.0, min(1.0, t))
    return QColor(
        round(a.red() + (b.red() - a.red()) * t),
        round(a.green() + (b.green() - a.green()) * t),
        round(a.blue() + (b.blue() - a.blue()) * t),
    ).name()


def repolish(widget: QWidget) -> None:
    """Re-apply stylesheet after changing a dynamic property."""
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)
    widget.update()


def set_variant(widget: QWidget, variant: str) -> None:
    widget.setProperty("variant", variant)
    repolish(widget)


class LogoMark(QWidget):
    """Compact painted app mark: dark tile + tracking reticle."""

    def __init__(self, parent: QWidget | None = None, size: int = 34):
        super().__init__(parent)
        self.setFixedSize(size, size)
        self._size = size
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        r = QRectF(0.5, 0.5, self._size - 1.0, self._size - 1.0)
        radius = self._size * 0.28
        grad = QLinearGradient(r.topLeft(), r.bottomRight())
        grad.setColorAt(0.0, QColor("#1E3A4C"))
        grad.setColorAt(1.0, QColor("#0C1B26"))
        p.setPen(QPen(QColor(ACCENT), 1.2))
        p.setBrush(grad)
        p.drawRoundedRect(r, radius, radius)

        # viewfinder corner ticks + target
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(ACCENT))
        cx = cy = self._size / 2.0
        p.drawEllipse(QPointF(cx, cy), self._size * 0.085, self._size * 0.085)
        pen = QPen(QColor(ACCENT), 1.5)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        rad = self._size * 0.23
        p.drawEllipse(QPointF(cx, cy), rad, rad)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            p.drawLine(
                QPointF(cx + dx * rad * 1.15, cy + dy * rad * 1.15),
                QPointF(cx + dx * rad * 1.75, cy + dy * rad * 1.75),
            )
        p.end()
