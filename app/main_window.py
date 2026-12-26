"""VisionTrack AI main window: Studio + Exhibition presentation modes."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, QSize, Qt, QTimer, QUrl
from PySide6.QtGui import (
    QDesktopServices,
    QFont,
    QGuiApplication,
    QKeySequence,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from . import __app_name__, __version__, theme
from .config import (
    PROJECT_ROOT,
    SAMPLE_VIDEO_REL,
    AppConfig,
    model_label,
    source_label,
)
from .pipeline import (
    STATE_ENDED,
    STATE_ERROR,
    STATE_IDLE,
    STATE_PAUSED,
    STATE_RUNNING,
    STATE_STARTING,
    Pipeline,
)
from .recorder import (
    RecorderError,
    ensure_output_dirs,
    export_history_csv,
    export_session_json,
)
from .sources import CameraInfo, list_cameras
from .settings_dialog import SettingsDialog
from .theme import (
    ACCENT,
    BORDER,
    BORDER_SOFT,
    CARD,
    DANGER,
    FAINT,
    INSET,
    MUTED,
    TEXT,
    TEXT_SOFT,
    WARN,
)
from .widgets import (
    ClassBarChart,
    CrossingCard,
    EventLogView,
    SparklineChart,
    StatTile,
    StatusChip,
    Toast,
    VideoCanvas,
    card_frame,
    format_elapsed,
    format_int,
    hline,
    make_label,
    vline,
)

log = logging.getLogger("visiontrack.ui")

WINDOW_TITLE = "VisionTrack AI — Real-Time Object Detection & Motion Tracking"
APP_NAME_HTML = (
    "<span style='color:#F5F9FD'>VisionTrack</span> "
    "<span style='color:#22D3EE'>AI</span>"
)

_STATE_CHIP = {
    STATE_IDLE: ("READY", "idle"),
    STATE_STARTING: ("STARTING", "starting"),
    STATE_RUNNING: ("LIVE", "live"),
    STATE_PAUSED: ("PAUSED", "paused"),
    STATE_ERROR: ("ERROR", "error"),
    STATE_ENDED: ("CLIP ENDED", "ended"),
}


def _find_combo_data(combo: QComboBox, target) -> int:
    for i in range(combo.count()):
        if combo.itemData(i) == target:
            return i
    return -1


# ==========================================================================
# Help dialog
# ==========================================================================
_HELP_HTML = """
<html><body>
<h2 style="color:#F3F8FD; margin-bottom:2px;">How VisionTrack AI works</h2>
<p style="color:#7E8FA4; margin-top:0;">Four local stages, all running on this machine — nothing is uploaded and no internet connection is needed.</p>

<table cellspacing="0" cellpadding="7" width="100%" style="margin-bottom:10px;">
<tr><td width="116" valign="top"><span style="color:#22D3EE; font-weight:700;">DETECTION</span></td>
<td style="color:#B9C6D6;">A pretrained <b style="color:#E9EFF7;">YOLO11n</b> model finds objects in each frame. By default only <b>everyday objects</b> are detected — person, phone, laptop, bag, bottle, cup, chair, car, book and similar — while irrelevant COCO classes (airplane, zebra, frisbee…) are filtered out. Every box carries a class name, confidence and coordinates mapped back to the source frame.</td></tr>
<tr><td valign="top"><span style="color:#A78BFA; font-weight:700;">TRACKING</span></td>
<td style="color:#B9C6D6;">A <b style="color:#E9EFF7;">ByteTrack</b> tracker links detections across frames into track IDs. IDs shown as <b>#12</b> are tracking numbers for this session, not biometric identities.</td></tr>
<tr><td valign="top"><span style="color:#34D399; font-weight:700;">TRAILS &amp; MOTION</span></td>
<td style="color:#B9C6D6;">Each track leaves a coloured trail following its box centre. Estimated image-plane velocity drives motion arrows, the "moving" highlight and the speed threshold. Units are pixels per second.</td></tr>
<tr><td valign="top"><span style="color:#FBBF24; font-weight:700;">COUNTING</span></td>
<td style="color:#B9C6D6;">An optional virtual line counts crossings in each direction using the track centre and a small hysteresis band. Horizontal lines count down / up; vertical lines count right / left.</td></tr>
</table>

<h3 style="color:#7E8FA4; letter-spacing:1px;">EVERYDAY OBJECTS &amp; CUSTOM CLASSES</h3>
<p style="color:#B9C6D6;">Detecting only the 40 everyday COCO classes removes noise and speeds nothing down — the filter is applied at detection time. Change the selection in <b style="color:#E9EFF7;">Settings → Classes</b> (press <b>Show all COCO classes</b> to reveal the rest).<br>
COCO has <b>no "stone" or "rock" class</b>, so stones cannot be detected with the bundled pretrained weights. To detect stones or any other custom item, train or obtain a YOLO detection model for those classes, drop the <b>.pt</b> file into the project folder and pick it under <b>Settings → Detection → Model weights</b> (or the Bundled model list). The Classes page then lists that model's own classes. For more accuracy on small objects, switch to the bundled <b>YOLO11s</b> model or raise the processing resolution to 512/640 (slower on CPU).</p>

<h3 style="color:#7E8FA4; letter-spacing:1px;">CONTROLS &amp; SHORTCUTS</h3>
<table cellspacing="0" cellpadding="5" width="100%">
<tr><td width="132" style="color:#E9EFF7;"><b>Space</b></td><td style="color:#B9C6D6;">Pause / resume processing</td></tr>
<tr><td style="color:#E9EFF7;"><b>S</b></td><td style="color:#B9C6D6;">Save an annotated snapshot</td></tr>
<tr><td style="color:#E9EFF7;"><b>R</b></td><td style="color:#B9C6D6;">Start / stop annotated video recording</td></tr>
<tr><td style="color:#E9EFF7;"><b>E</b> or <b>F11</b></td><td style="color:#B9C6D6;">Enter / leave Exhibition mode (maximised presentation view)</td></tr>
<tr><td style="color:#E9EFF7;"><b>Esc</b></td><td style="color:#B9C6D6;">Leave Exhibition mode</td></tr>
<tr><td style="color:#E9EFF7;"><b>Ctrl + R</b></td><td style="color:#B9C6D6;">Reset session statistics and tracking IDs</td></tr>
<tr><td style="color:#E9EFF7;"><b>Ctrl + ,</b></td><td style="color:#B9C6D6;">Open Settings</td></tr>
<tr><td style="color:#E9EFF7;"><b>F1</b> or <b>H</b></td><td style="color:#B9C6D6;">Open this help</td></tr>
</table>

<h3 style="color:#7E8FA4; letter-spacing:1px;">WHAT THE METRICS MEAN</h3>
<table cellspacing="0" cellpadding="5" width="100%">
<tr><td width="190" style="color:#E9EFF7;"><b>Objects now</b></td><td style="color:#B9C6D6;">Tracked objects visible in the latest processed frame.</td></tr>
<tr><td style="color:#E9EFF7;"><b>Recently lost</b></td><td style="color:#B9C6D6;">Tracks not detected in the latest frame but still inside the display timeout and eligible to re-appear.</td></tr>
<tr><td style="color:#E9EFF7;"><b>Unique tracks</b></td><td style="color:#B9C6D6;">Distinct ByteTrack IDs seen since the session started or was reset. Cumulative, not the number of people in the room.</td></tr>
<tr><td style="color:#E9EFF7;"><b>Detection events</b></td><td style="color:#B9C6D6;">Detected boxes summed over all processed frames. One object seen for 10 frames counts 10 times.</td></tr>
<tr><td style="color:#E9EFF7;"><b>Avg inference</b></td><td style="color:#B9C6D6;">Rolling average milliseconds per processed frame for YOLO inference + tracking (not rendering).</td></tr>
<tr><td style="color:#E9EFF7;"><b>Processing FPS</b></td><td style="color:#B9C6D6;">Frames actually processed and displayed per second, measured over a short sliding window.</td></tr>
<tr><td style="color:#E9EFF7;"><b>Speed / arrows</b></td><td style="color:#B9C6D6;">Estimated image-plane speed in pixels/second from smoothed track-centre displacement. <b>Not</b> calibrated real-world speed.</td></tr>
<tr><td style="color:#E9EFF7;"><b>Line crossings</b></td><td style="color:#B9C6D6;">Directional counts when a track centre crosses the virtual line. Counts reset when the line position or orientation changes, or when session stats are reset.</td></tr>
</table>

<h3 style="color:#7E8FA4; letter-spacing:1px;">EXHIBITION MODE</h3>
<p style="color:#B9C6D6;">Press <b style="color:#E9EFF7;">E</b> or click <b style="color:#E9EFF7;">Exhibition</b>. The sidebar and configuration controls hide, the live view fills the screen with larger labels, and a compact metrics strip stays visible. If the session is idle, Exhibition mode starts the current source automatically. Use <b>Reset</b> between visitors to clear IDs and counts, <b>Split view</b> to compare the raw input with the annotated output, <b>Snapshot</b> to keep a still, and <b>Esc</b> to return to Studio.</p>

<h3 style="color:#7E8FA4; letter-spacing:1px;">LIMITATIONS — HONEST NOTES</h3>
<ul style="color:#B9C6D6;">
<li>ByteTrack associates detections by motion and overlap only; it has no appearance re-identification. IDs can swap after long occlusions, in dense crowds, or when someone leaves and re-enters the frame.</li>
<li>Detection quality depends on the selected model, lighting, distance and motion blur. The bundled weights know only COCO classes; small objects (a distant phone) may need 512/640 processing resolution, and the more accurate YOLO11s runs at only a few frames per second on CPU. Confidence is a model score, not a guarantee, and false positives can still occur.</li>
<li>Stones, specific product parts and other non-COCO objects are not recognised by the bundled model; they require a custom-trained YOLO model selected in Settings → Detection.</li>
<li>Speeds, motion directions and crossing counts are estimated in the 2D image plane. Camera motion or perspective changes the numbers; they are not calibrated measurements.</li>
<li>Crossing counts can miss or double-count in dense scenes if a track is briefly lost or re-identified near the line.</li>
<li>On a CPU-only machine (no NVIDIA GPU) YOLO11n runs at roughly 5–15 FPS depending on resolution. The first start takes a few seconds while torch and the model load.</li>
<li>Recordings capture rendered annotated frames at a measured processing frame rate, so they are not real-time smooth if inference is slower than the source.</li>
</ul>

<h3 style="color:#7E8FA4; letter-spacing:1px;">OUTPUTS &amp; PRIVACY</h3>
<p style="color:#B9C6D6;">Everything stays local in <b style="color:#E9EFF7;">outputs/</b>: <b>snapshots/</b> (annotated JPEGs), <b>recordings/</b> (annotated MP4/AVI), <b>exports/</b> (CSV history and JSON analytics), and <b>logs/</b> (rotating diagnostic log). Existing files are never deleted. The app uses no cloud services, accounts or network connections at runtime.</p>
</body></html>
"""


class HelpDialog(QDialog):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Help — VisionTrack AI")
        self.setModal(True)
        self.setMinimumSize(760, 580)
        self.resize(860, 700)
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        header = QFrame()
        header.setObjectName("DialogHeader")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(20, 12, 16, 12)
        hl.setSpacing(10)
        hl.addWidget(theme.LogoMark(size=32))
        titles = QVBoxLayout()
        titles.setSpacing(0)
        t = QLabel(f"{__app_name__} — Help")
        t.setProperty("role", "brand")
        titles.addWidget(t)
        titles.addWidget(
            make_label(
                f"Version {__version__} · local, offline real-time object detection and motion tracking",
                "cardSub",
            )
        )
        hl.addLayout(titles)
        hl.addStretch(1)
        root.addWidget(header)

        browser = QTextBrowser()
        browser.setOpenExternalLinks(False)
        browser.setFrameShape(QFrame.Shape.NoFrame)
        browser.setStyleSheet(
            "QTextBrowser { background: transparent; border: none; padding: 16px 22px; "
            "color: #B9C6D6; font-size: 10pt; }"
        )
        browser.document().setDefaultStyleSheet(
            "body { color: #B9C6D6; font-family: 'Lato', 'Noto Sans', sans-serif; font-size: 10pt; }"
            "h2 { color: #F3F8FD; font-size: 14pt; font-weight: 700; margin: 0 0 4px 0; }"
            "h3 { color: #7E8FA4; font-size: 8.5pt; font-weight: 700; margin: 16px 0 4px 0; }"
            "p, li { color: #B9C6D6; font-size: 10pt; }"
            "b { color: #E9EFF7; }"
            "ul { margin-top: 2px; }"
        )
        browser.setHtml(_HELP_HTML)
        browser.verticalScrollBar().setStyleSheet(
            "QScrollBar:vertical { background: transparent; width: 9px; margin: 4px; }"
            "QScrollBar::handle:vertical { background: #2D4058; border-radius: 4px; min-height: 30px; }"
            "QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0px; }"
        )
        root.addWidget(browser, 1)

        footer = QFrame()
        footer.setObjectName("DialogFooter")
        fl = QHBoxLayout(footer)
        fl.setContentsMargins(18, 10, 18, 12)
        fl.setSpacing(8)
        note = make_label("All processing happens locally on this machine.", "hint")
        fl.addWidget(note)
        fl.addStretch(1)
        close_btn = QPushButton("Close")
        close_btn.setProperty("variant", "primary")
        close_btn.setDefault(True)
        close_btn.clicked.connect(self.accept)
        fl.addWidget(close_btn)
        root.addWidget(footer)


# ==========================================================================
# Main window
# ==========================================================================
class MainWindow(QMainWindow):
    def __init__(self, config: AppConfig, pipeline: Pipeline | None = None):
        super().__init__()
        self.cfg = config.copy()
        self.pipeline = pipeline if pipeline is not None else Pipeline(self.cfg, self)
        self._cameras: list[CameraInfo] = []
        self._last_seq: int = -1
        self._last_event_seq: int = -1
        self._frame_dirty: bool = False
        self._state: str = self.pipeline.state
        self._exhibition: bool = bool(self.pipeline.config.exhibition)
        self._sidebar_collapsed: bool = False
        self._was_maximized: bool = False
        self._pre_expo_geometry = None
        self._settings_open: bool = False
        self._help_dialog: HelpDialog | None = None
        self._last_dims: tuple[int, int] | None = None

        self.setWindowTitle(WINDOW_TITLE)
        self.setMinimumSize(1100, 660)
        self._size_window()

        self._build_ui()
        self._install_shortcuts()
        self._wire_pipeline()

        # Refresh timers: UI frame pump + analytics refresh.
        self._frame_timer = QTimer(self)
        self._frame_timer.setInterval(33)
        self._frame_timer.timeout.connect(self._refresh_frame)
        self._frame_timer.start()
        self._stats_timer = QTimer(self)
        self._stats_timer.setInterval(200)
        self._stats_timer.timeout.connect(self._refresh_analytics)
        self._stats_timer.start()

        self._apply_initial_mode()
        # One catch-up refresh once the event loop runs.
        QTimer.singleShot(0, self._initial_refresh)

    # ------------------------------------------------------------------
    # Construction helpers
    # ------------------------------------------------------------------
    def _size_window(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            self.resize(1400, 800)
            return
        avail = screen.availableGeometry()
        w = max(1100, min(1480, avail.width() - 56))
        h = max(660, min(860, avail.height() - 56))
        self.resize(w, h)
        self.move(
            avail.x() + max(0, (avail.width() - w) // 2),
            avail.y() + max(0, (avail.height() - h) // 2),
        )

    def _build_ui(self) -> None:
        central = QWidget()
        central.setObjectName("CentralRoot")
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        root.addWidget(self._build_top_bar())
        root.addWidget(self._build_body(), 1)
        root.addWidget(self._build_bottom_bar())

        self._toast = Toast(central)
        self._toast.setFixedHeight(40)

    # -- top bar --------------------------------------------------------
    def _build_top_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("TopBar")
        bar.setFixedHeight(56)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(16, 0, 12, 0)
        lay.setSpacing(8)

        # Brand ---------------------------------------------------------
        brand_box = QWidget()
        bl = QHBoxLayout(brand_box)
        bl.setContentsMargins(0, 0, 0, 0)
        bl.setSpacing(10)
        bl.addWidget(theme.LogoMark(size=32), 0, Qt.AlignmentFlag.AlignVCenter)
        titles = QVBoxLayout()
        titles.setSpacing(0)
        titles.setContentsMargins(0, 0, 0, 0)
        brand = QLabel(APP_NAME_HTML)
        brand.setProperty("role", "brand")
        brand.setTextFormat(Qt.TextFormat.RichText)
        titles.addWidget(brand)
        sub = make_label("REAL-TIME OBJECT DETECTION & MOTION TRACKING", "brandSub")
        f = sub.font()
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.9)
        sub.setFont(f)
        titles.addWidget(sub)
        bl.addLayout(titles)
        lay.addWidget(brand_box)
        lay.addStretch(1)

        # Status chips --------------------------------------------------
        self._source_chip = StatusChip("Camera 0", "neutral")
        self._source_chip.setToolTip("Current input source")
        self._model_chip = StatusChip("YOLO11n · CPU", "neutral")
        self._state_chip = StatusChip("READY", "idle")
        self._fps_chip = StatusChip("-- FPS", "idle")
        self._fps_chip.setToolTip("Measured processing frame rate")
        for chip in (
            self._source_chip,
            self._model_chip,
            self._state_chip,
            self._fps_chip,
        ):
            lay.addWidget(chip, 0, Qt.AlignmentFlag.AlignVCenter)
        lay.addSpacing(4)

        # Studio / Exhibition segmented switch ---------------------------
        self._mode_box = QFrame()
        self._mode_box.setObjectName("SegmentBox")
        ml = QHBoxLayout(self._mode_box)
        ml.setContentsMargins(3, 3, 3, 3)
        ml.setSpacing(2)
        self._studio_btn = QPushButton("Studio")
        self._studio_btn.setProperty("variant", "segment")
        self._studio_btn.setCheckable(True)
        self._studio_btn.setChecked(True)
        self._studio_btn.setToolTip(
            "Full monitoring workspace with analytics and settings"
        )
        self._expo_btn = QPushButton("Exhibition")
        self._expo_btn.setProperty("variant", "segment")
        self._expo_btn.setCheckable(True)
        self._expo_btn.setToolTip(
            "Presentation mode: larger labels, minimal controls (E)"
        )
        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        self._mode_group.addButton(self._studio_btn)
        self._mode_group.addButton(self._expo_btn)
        ml.addWidget(self._studio_btn)
        ml.addWidget(self._expo_btn)
        self._studio_btn.clicked.connect(lambda: self._set_exhibition(False))
        self._expo_btn.clicked.connect(lambda: self._set_exhibition(True))
        lay.addWidget(self._mode_box, 0, Qt.AlignmentFlag.AlignVCenter)

        # Tool buttons ----------------------------------------------------
        self._top_settings_btn = self._icon_button(
            "settings", "Settings (Ctrl+,)", self._open_settings
        )
        lay.addWidget(self._top_settings_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        self._top_help_btn = self._icon_button(
            "help", "Help & shortcuts (F1)", self._open_help
        )
        lay.addWidget(self._top_help_btn, 0, Qt.AlignmentFlag.AlignVCenter)

        self._exit_expo_btn = QPushButton(" Exit Exhibition")
        self._exit_expo_btn.setProperty("variant", "outline")
        self._exit_expo_btn.setIcon(theme.icon("exit_expand", TEXT_SOFT, 15))
        self._exit_expo_btn.setIconSize(QSize(15, 15))
        self._exit_expo_btn.setToolTip("Return to the Studio workspace (Esc)")
        self._exit_expo_btn.clicked.connect(lambda: self._set_exhibition(False))
        self._exit_expo_btn.hide()
        lay.addWidget(self._exit_expo_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        return bar

    def _icon_button(self, icon_name: str, tooltip: str, callback) -> QPushButton:
        btn = QPushButton()
        btn.setProperty("variant", "icon")
        btn.setFixedSize(34, 34)
        btn.setIcon(theme.icon(icon_name, TEXT_SOFT, 18))
        btn.setIconSize(QSize(18, 18))
        btn.setToolTip(tooltip)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.clicked.connect(callback)
        return btn

    # -- body -----------------------------------------------------------
    def _build_body(self) -> QWidget:
        body = QWidget()
        lay = QHBoxLayout(body)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)

        # Left column: canvas + exhibition analytics strip ---------------
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(14, 12, 14, 10)
        ll.setSpacing(10)
        self.canvas = VideoCanvas()
        ll.addWidget(self.canvas, 1)

        self.expo_panel = QFrame()
        self.expo_panel.setProperty("variant", "card")
        el = QVBoxLayout(self.expo_panel)
        el.setContentsMargins(16, 10, 16, 11)
        el.setSpacing(4)
        self._expo_metrics_label = QLabel("")
        self._expo_metrics_label.setProperty("role", "expoMetric")
        self._expo_metrics_label.setTextFormat(Qt.TextFormat.RichText)
        self._expo_metrics_label.setWordWrap(True)
        self._expo_metrics_label.setToolTip("Live metrics for the current session")
        el.addWidget(self._expo_metrics_label)
        explain = QLabel(
            "<span style='color:#22D3EE; font-weight:700'>DETECTION</span> locates objects in each frame"
            " &nbsp;→&nbsp; <span style='color:#A78BFA; font-weight:700'>TRACKING</span> links detections"
            " over time into IDs &nbsp;→&nbsp; <span style='color:#34D399; font-weight:700'>TRAILS &amp; ARROWS</span>"
            " show recent image-plane movement. &nbsp;IDs are tracking numbers, not biometric identities."
        )
        explain.setProperty("role", "expoExplain")
        explain.setTextFormat(Qt.TextFormat.RichText)
        explain.setWordWrap(True)
        el.addWidget(explain)
        self.expo_panel.hide()
        ll.addWidget(self.expo_panel)
        lay.addWidget(left, 1)

        # Collapsed rail --------------------------------------------------
        self.rail = QFrame()
        self.rail.setObjectName("Rail")
        self.rail.setFixedWidth(40)
        rl = QVBoxLayout(self.rail)
        rl.setContentsMargins(4, 12, 4, 8)
        rl.setSpacing(8)
        self._expand_btn = QPushButton()
        self._expand_btn.setProperty("variant", "icon")
        self._expand_btn.setFixedSize(30, 30)
        self._expand_btn.setIcon(theme.icon("chevron_left", TEXT_SOFT, 16))
        self._expand_btn.setIconSize(QSize(16, 16))
        self._expand_btn.setToolTip("Show analytics panel")
        self._expand_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._expand_btn.clicked.connect(lambda: self._set_sidebar_collapsed(False))
        rl.addWidget(self._expand_btn, 0, Qt.AlignmentFlag.AlignHCenter)
        rl.addStretch(1)
        self.rail.hide()
        lay.addWidget(self.rail)

        # Sidebar ---------------------------------------------------------
        self._build_sidebar(lay)
        return body

    def _build_sidebar(self, parent_lay: QHBoxLayout) -> None:
        self.sidebar = QFrame()
        self.sidebar.setObjectName("Sidebar")
        self.sidebar.setFixedWidth(338)
        sl = QVBoxLayout(self.sidebar)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setSpacing(0)

        scroll = QScrollArea()
        scroll.setObjectName("SidebarScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        inner.setObjectName("SidebarInner")
        inner.setStyleSheet("QWidget#SidebarInner { background: transparent; }")
        v = QVBoxLayout(inner)
        v.setContentsMargins(14, 12, 12, 14)
        v.setSpacing(10)

        # Header ---------------------------------------------------------
        head = QHBoxLayout()
        head.setSpacing(8)
        title = make_label("ANALYTICS", "section")
        f = title.font()
        f.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.0)
        title.setFont(f)
        head.addWidget(title)
        head.addStretch(1)
        self._elapsed_label = make_label("Session 00:00", "cardSub")
        head.addWidget(self._elapsed_label)
        collapse_btn = QPushButton()
        collapse_btn.setProperty("variant", "icon")
        collapse_btn.setFixedSize(26, 26)
        collapse_btn.setIcon(theme.icon("chevron_right", MUTED, 15))
        collapse_btn.setIconSize(QSize(15, 15))
        collapse_btn.setToolTip("Collapse analytics panel")
        collapse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        collapse_btn.clicked.connect(lambda: self._set_sidebar_collapsed(True))
        head.addWidget(collapse_btn)
        v.addLayout(head)

        # KPI grid -------------------------------------------------------
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(8)
        self.tile_objects = StatTile("Objects now", "0", "0 recently lost")
        self.tile_tracks = StatTile("Unique tracks", "0", "cumulative IDs")
        self.tile_detections = StatTile("Detection events", "0", "boxes across frames")
        self.tile_latency = StatTile("Avg inference", "—", "moving average")
        self.tile_fps = StatTile("Processing FPS", "—", "measured rate")
        self.tile_resolution = StatTile("Frame size", "—", "source px · infer —")
        tiles = [
            (self.tile_objects, 0, 0),
            (self.tile_tracks, 0, 1),
            (self.tile_detections, 1, 0),
            (self.tile_latency, 1, 1),
            (self.tile_fps, 2, 0),
            (self.tile_resolution, 2, 1),
        ]
        for tile, r, c in tiles:
            grid.addWidget(tile, r, c)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        v.addLayout(grid)

        # Class chart ----------------------------------------------------
        card, cl = self._sidebar_card("Objects by Class")
        self.class_chart = ClassBarChart()
        cl.addWidget(self.class_chart)
        v.addWidget(card)

        # Sparkline ------------------------------------------------------
        card, cl = self._sidebar_card("Objects Over Time")
        cl.addWidget(make_label("Visible tracked objects · recent window", "cardSub"))
        self.sparkline = SparklineChart()
        cl.addWidget(self.sparkline)
        v.addWidget(card)

        # Crossing -------------------------------------------------------
        self.crossing_card = CrossingCard()
        v.addWidget(self.crossing_card)

        # Event log ------------------------------------------------------
        card, cl = self._sidebar_card("Recent Activity")
        self.event_log = EventLogView()
        cl.addWidget(self.event_log)
        v.addWidget(card)

        # Session data ---------------------------------------------------
        card, cl = self._sidebar_card("Session Data")
        row = QHBoxLayout()
        row.setSpacing(6)
        self._export_csv_btn = QPushButton(" Export CSV")
        self._export_csv_btn.setProperty("variant", "outline")
        self._export_csv_btn.setIcon(theme.icon("download", TEXT_SOFT, 14))
        self._export_csv_btn.setIconSize(QSize(14, 14))
        self._export_csv_btn.setToolTip(
            "Export objects-over-time history to outputs/exports/*.csv"
        )
        self._export_csv_btn.clicked.connect(self._on_export_csv)
        row.addWidget(self._export_csv_btn, 1)
        self._export_json_btn = QPushButton(" Export JSON")
        self._export_json_btn.setProperty("variant", "outline")
        self._export_json_btn.setIcon(theme.icon("download", TEXT_SOFT, 14))
        self._export_json_btn.setIconSize(QSize(14, 14))
        self._export_json_btn.setToolTip(
            "Export the full analytics snapshot (summary, history, events) to outputs/exports/*.json"
        )
        self._export_json_btn.clicked.connect(self._on_export_json)
        row.addWidget(self._export_json_btn, 1)
        cl.addLayout(row)
        cl.addWidget(
            make_label(
                "CSV: objects over time · JSON: full session snapshot",
                "hint",
                wrap=True,
            )
        )
        v.addWidget(card)
        v.addStretch(1)

        scroll.setWidget(inner)
        sl.addWidget(scroll)
        parent_lay.addWidget(self.sidebar)

    def _sidebar_card(self, title: str) -> tuple[QFrame, QVBoxLayout]:
        card = QFrame()
        card.setProperty("variant", "card")
        cl = QVBoxLayout(card)
        cl.setContentsMargins(14, 12, 13, 12)
        cl.setSpacing(7)
        row = QHBoxLayout()
        row.setSpacing(8)
        t = QLabel(title)
        t.setProperty("role", "cardTitle")
        row.addWidget(t)
        row.addStretch(1)
        cl.addLayout(row)
        return card, cl

    # -- bottom control bar ---------------------------------------------
    def _build_bottom_bar(self) -> QFrame:
        bar = QFrame()
        bar.setObjectName("BottomBar")
        bar.setFixedHeight(60)
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(14, 0, 14, 0)
        lay.setSpacing(6)
        self._bottom_lay = lay

        # Hidden in Studio, expands in Exhibition to centre controls.
        self._lead_spacer = QWidget()
        self._lead_spacer.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        self._lead_spacer.hide()
        lay.addWidget(self._lead_spacer)

        # Transport ------------------------------------------------------
        self._start_btn = QPushButton(" Start")
        self._start_btn.setProperty("variant", "primary")
        self._start_btn.setIcon(theme.icon("play", "#04151C", 15, "#57707C"))
        self._start_btn.setIconSize(QSize(15, 15))
        self._start_btn.setToolTip("Start detection on the selected source")
        self._start_btn.clicked.connect(self._on_start_clicked)
        lay.addWidget(self._start_btn)

        self._stop_btn = QPushButton(" Stop")
        self._stop_btn.setProperty("variant", "outline")
        self._stop_btn.setIcon(theme.icon("stop", TEXT_SOFT, 14))
        self._stop_btn.setIconSize(QSize(14, 14))
        self._stop_btn.setToolTip("Stop the session and release the camera")
        self._stop_btn.clicked.connect(self._on_stop_clicked)
        lay.addWidget(self._stop_btn)

        self._pause_btn = QPushButton(" Pause")
        self._pause_btn.setProperty("variant", "outline")
        self._pause_btn.setIcon(theme.icon("pause", TEXT_SOFT, 14))
        self._pause_btn.setIconSize(QSize(14, 14))
        self._pause_btn.setToolTip("Pause or resume processing (Space)")
        self._pause_btn.clicked.connect(self._on_pause_clicked)
        lay.addWidget(self._pause_btn)

        self._div_transport = vline()
        lay.addWidget(self._div_transport)

        # Source selector ------------------------------------------------
        self.source_combo = QComboBox()
        self.source_combo.setFixedWidth(182)
        self.source_combo.setToolTip(
            "Input source — switch cameras, the bundled demo clip or a local video file"
        )
        self.source_combo.activated.connect(self._on_source_combo_activated)
        lay.addWidget(self.source_combo)

        # Overlay toggles ------------------------------------------------
        self._toggle_buttons: dict[str, QPushButton] = {}
        toggle_specs = [
            ("show_boxes", "Boxes", "Show bounding boxes around detected objects"),
            ("show_labels", "Labels", "Show class names on detection labels"),
            ("show_ids", "IDs", "Show tracking IDs on detection labels"),
            ("show_trails", "Trails", "Show fading motion trails per track"),
            (
                "show_arrows",
                "Arrows",
                "Show motion direction arrows for moving objects",
            ),
        ]
        for key, label, tip in toggle_specs:
            b = QPushButton(label)
            b.setProperty("variant", "chip")
            b.setCheckable(True)
            b.setToolTip(tip)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            b.clicked.connect(lambda checked, k=key: self._on_toggle_chip(k, checked))
            self._toggle_buttons[key] = b
            lay.addWidget(b)

        self._div_capture = vline()
        lay.addWidget(self._div_capture)

        # Capture --------------------------------------------------------
        self._snapshot_btn = QPushButton(" Snapshot")
        self._snapshot_btn.setProperty("variant", "outline")
        self._snapshot_btn.setIcon(theme.icon("snapshot", TEXT_SOFT, 15))
        self._snapshot_btn.setIconSize(QSize(15, 15))
        self._snapshot_btn.setToolTip(
            "Save an annotated snapshot to outputs/snapshots (S)"
        )
        self._snapshot_btn.clicked.connect(self._on_snapshot_clicked)
        lay.addWidget(self._snapshot_btn)

        self._record_btn = QPushButton(" Record")
        self._record_btn.setProperty("variant", "outline")
        self._record_btn.setIcon(theme.icon("record", "#FB7185", 15))
        self._record_btn.setIconSize(QSize(15, 15))
        self._record_btn.setToolTip(
            "Record annotated MP4 video to outputs/recordings (R)"
        )
        self._record_btn.clicked.connect(self._on_record_clicked)
        lay.addWidget(self._record_btn)

        self._div_tools = vline()
        lay.addWidget(self._div_tools)

        # Tools ----------------------------------------------------------
        self._settings_btn = QPushButton(" Settings")
        self._settings_btn.setProperty("variant", "outline")
        self._settings_btn.setIcon(theme.icon("settings", TEXT_SOFT, 15))
        self._settings_btn.setIconSize(QSize(15, 15))
        self._settings_btn.setToolTip("Open settings (Ctrl+,)")
        self._settings_btn.clicked.connect(self._open_settings)
        lay.addWidget(self._settings_btn)

        self._reset_btn = QPushButton(" Reset")
        self._reset_btn.setProperty("variant", "outline")
        self._reset_btn.setIcon(theme.icon("reset", TEXT_SOFT, 15))
        self._reset_btn.setIconSize(QSize(15, 15))
        self._reset_btn.setToolTip(
            "Reset session statistics, IDs, trails and crossing counts (Ctrl+R)"
        )
        self._reset_btn.clicked.connect(self._on_reset_clicked)
        lay.addWidget(self._reset_btn)

        self._lead_end = QSpacer()  # controls where the trailing stretch begins
        lay.addWidget(self._lead_end)
        lay.addStretch(1)

        # Exhibition-only split toggle at far right ------------------------
        self._split_btn = QPushButton(" Split view")
        self._split_btn.setProperty("variant", "chip")
        self._split_btn.setCheckable(True)
        self._split_btn.setIcon(theme.icon("split", TEXT_SOFT, 15))
        self._split_btn.setIconSize(QSize(15, 15))
        self._split_btn.setToolTip(
            "Compare the raw input (left) with the annotated tracking view (right)"
        )
        self._split_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._split_btn.toggled.connect(self._on_split_toggled)
        self._split_btn.hide()
        lay.addWidget(self._split_btn)

        # Studio-only widgets (hidden in Exhibition).
        self._studio_only: list[QWidget] = [
            self.source_combo,
            *self._toggle_buttons.values(),
            self._div_capture,
            self._div_tools,
            self._settings_btn,
        ]
        return bar

    # ------------------------------------------------------------------
    # Shortcuts
    # ------------------------------------------------------------------
    def _install_shortcuts(self) -> None:
        def add(key: str, callback) -> QShortcut:
            sc = QShortcut(QKeySequence(key), self)
            sc.setContext(Qt.ShortcutContext.WindowShortcut)
            sc.activated.connect(callback)
            return sc

        self._shortcuts: list[QShortcut] = [
            add("Space", self._shortcut_pause),
            add("S", self._on_snapshot_clicked),
            add("R", self._on_record_clicked),
            add("E", lambda: self._set_exhibition(not self._exhibition)),
            add("F11", lambda: self._set_exhibition(not self._exhibition)),
            add("Esc", self._shortcut_escape),
            add("Ctrl+,", self._open_settings),
            add("F1", self._open_help),
            add("H", self._open_help),
            add("Ctrl+R", self._on_reset_clicked),
        ]

    def _shortcut_pause(self) -> None:
        if self.pipeline.state in (STATE_RUNNING, STATE_PAUSED):
            self._on_pause_clicked()

    def _shortcut_escape(self) -> None:
        if self._exhibition:
            self._set_exhibition(False)

    # ------------------------------------------------------------------
    # Signal wiring
    # ------------------------------------------------------------------
    def _wire_pipeline(self) -> None:
        p = self.pipeline
        p.stateChanged.connect(self._on_state_changed)
        p.frameAvailable.connect(self._on_frame_available)
        p.errorOccurred.connect(self._on_error)
        p.toast.connect(self._on_toast)
        p.recordingChanged.connect(self._on_recording_changed)
        p.sourceChanged.connect(self._on_source_changed)

    def _initial_refresh(self) -> None:
        self._refresh_cameras()
        self._populate_source_combo()
        self._sync_config_ui()
        self._on_state_changed(self.pipeline.state)
        self._refresh_analytics()

    def _apply_initial_mode(self) -> None:
        """Apply persisted Exhibition flag to the freshly built window."""
        on = bool(self.pipeline.config.exhibition)
        self._exhibition = on
        self._apply_mode_visibility(on)
        self._sync_mode_buttons()

    # ------------------------------------------------------------------
    # State / overlay handling
    # ------------------------------------------------------------------
    def _on_state_changed(self, state: str) -> None:
        state = str(state)
        log.info("UI saw state: %s", state)
        self._state = state
        if state in (STATE_STARTING, STATE_IDLE):
            # New session (or clean stop): start from an empty stage.
            self._last_seq = -1
            self.canvas.clear_frames()
            self._last_dims = None
            self._last_event_seq = -1
            self.event_log.set_events([], seq=-1)
        if state == STATE_IDLE:
            self._last_event_seq = -1
        chip = _STATE_CHIP.get(state, ("READY", "idle"))
        self._state_chip.set_state(*chip)
        self._update_overlay(state)
        self._update_controls_state()
        self._on_toast_queue_flush(state)
        self._refresh_analytics()
        if state == STATE_RUNNING:
            # Make sure the latest frame appears right away.
            self._frame_dirty = True

    def _on_toast_queue_flush(self, state: str) -> None:
        if state == STATE_IDLE:
            self._sync_config_ui()

    def _update_overlay(self, state: str) -> None:
        cfg = self.pipeline.config
        src = source_label(cfg)
        model = model_label(cfg.model_path)
        if state == STATE_IDLE:
            no_cam = (not self._cameras) and cfg.source_type == "camera"
            msg = (
                "Chrome-free local detection: the camera list is empty, so explore the bundled demo clip instead. "
                "No internet or cloud account is required."
                if no_cam
                else "Start a live camera or explore the bundled demo clip. Detection runs locally — no internet or cloud account required."
            )
            self.canvas.set_overlay(
                "idle",
                "Ready when you are",
                msg,
                [
                    ("Start detection", self._on_start_clicked, "primary"),
                    ("Run demo clip", self._start_demo, "secondary"),
                ],
                hint="Space pause · S snapshot · R record · E exhibition mode",
            )
        elif state == STATE_STARTING:
            detail = f"Opening {src} and loading {model}. The first run can take a few seconds while the model warms up."
            self.canvas.set_overlay("starting", "Starting session…", detail, [])
        elif state == STATE_RUNNING:
            self.canvas.set_overlay("running")
        elif state == STATE_PAUSED:
            self.canvas.set_overlay("paused")
        elif state == STATE_ERROR:
            title, message = (
                self.pipeline.last_error
                if self.pipeline.last_error
                else (
                    "Session error",
                    "The session stopped unexpectedly. Check the log or try again.",
                )
            )
            actions: list[tuple[str, object, str]] = [
                ("Try again", self._on_start_clicked, "primary"),
                ("Run demo clip", self._start_demo, "secondary"),
            ]
            hint = (
                "Check the camera connection or choose another source below."
                if cfg.source_type == "camera"
                else "Check the file path in Settings or switch to the bundled demo clip."
            )
            self.canvas.set_overlay(
                "error", str(title), str(message), actions, hint=hint
            )
        elif state == STATE_ENDED:
            self.canvas.set_overlay(
                "ended",
                "Clip finished",
                "The end of the video was reached. Replay it or continue with the looping demo clip.",
                [
                    ("Replay", self._on_start_clicked, "primary"),
                    ("Run demo clip", self._start_demo, "secondary"),
                ],
            )

    # ------------------------------------------------------------------
    # Pipeline signal handlers
    # ------------------------------------------------------------------
    def _on_frame_available(self) -> None:
        self._frame_dirty = True

    def _on_error(self, title: str, message: str) -> None:
        log.warning("Pipeline error: %s — %s", title, message)
        # Overlay is populated from pipeline.last_error on the state change.

    def _on_toast(self, level: str, message: str) -> None:
        log.info("Toast [%s]: %s", level, message)
        self._toast.show_message(level, message)

    def _on_recording_changed(self, active: bool) -> None:
        self._update_recording_ui(bool(active))
        self._update_controls_state()

    def _on_source_changed(self, info: dict) -> None:
        info = info or {}
        log.info("Source opened: %s", info)
        label = info.get("label") or (
            "Demo clip"
            if info.get("kind") == "video" and self.pipeline.config.is_sample_video()
            else self._source_text(self.pipeline.config)
        )
        if info.get("name") and info.get("kind") == "camera":
            tip = f"{label} — {info.get('name')}"
        else:
            tip = label
        w, h, fps = info.get("width"), info.get("height"), info.get("fps")
        if w and h:
            tip += f" · {int(w)}×{int(h)}" + (f" @ {float(fps):.1f} fps" if fps else "")
        self._source_chip.set_state(label, "neutral")
        self._source_chip.setToolTip(tip)

    def _refresh_frame(self) -> None:
        if not self._frame_dirty:
            return
        self._frame_dirty = False
        try:
            disp = self.pipeline.latest_display()
        except Exception:
            disp = None
        if not disp or disp.get("seq") is None:
            return
        seq = int(disp.get("seq", -1))
        if seq == self._last_seq:
            return
        self._last_seq = seq
        annotated = disp.get("annotated")
        raw = disp.get("raw")
        if annotated is None:
            return
        self.canvas.set_frames(annotated, raw, seq)
        w = disp.get("width") or getattr(annotated, "shape", [0, 0])[1]
        h = disp.get("height") or getattr(annotated, "shape", [0, 0])[0]
        if w and h:
            self._last_dims = (int(w), int(h))
            self._update_frame_tile()

    def _update_frame_tile(self) -> None:
        if self._last_dims:
            w, h = self._last_dims
            size_txt = f"{w}×{h}"
        else:
            size_txt = "—"
        imgsz = self.pipeline.config.imgsz
        self.tile_resolution.set_values(size_txt, f"source px · infer {imgsz}")

    # ------------------------------------------------------------------
    # Analytics refresh
    # ------------------------------------------------------------------
    def _refresh_analytics(self) -> None:
        try:
            snap = self.pipeline.stats_snapshot()
        except Exception:
            log.exception("Could not read analytics snapshot")
            return
        cfg = self.pipeline.config
        state = self.pipeline.state
        visible = int(snap.get("visible", 0))
        lost = int(snap.get("lost", 0))
        frames = int(snap.get("frames_processed", 0))
        fps = float(snap.get("fps", 0.0) or 0.0)
        latency = float(snap.get("avg_latency_ms", 0.0) or 0.0)

        # Tiles ---------------------------------------------------------
        self.tile_objects.set_values(
            format_int(visible),
            f"{format_int(lost)} recently lost",
            "accent" if visible > 0 else "default",
        )
        self.tile_tracks.set_values(
            format_int(snap.get("unique_tracks", 0)), "cumulative IDs"
        )
        self.tile_detections.set_values(
            format_int(snap.get("detections_total", 0)), "boxes across frames"
        )
        self.tile_latency.set_values(
            f"{latency:.0f} ms" if frames > 0 else "—", "moving average"
        )
        self.tile_fps.set_values(f"{fps:.1f}" if frames > 0 else "—", "measured rate")
        self._update_frame_tile()

        # Charts --------------------------------------------------------
        self.class_chart.set_data(snap.get("class_counts") or {})
        self.sparkline.set_data(snap.get("history") or [])
        crossing = snap.get("crossing") or {}
        self.crossing_card.update_from(
            crossing,
            enabled=bool(cfg.line_enabled)
            and bool(self.pipeline.render_options.show_boxes or True),
        )

        # Activity log only when a new event arrived ---------------------
        ev_seq = int(snap.get("event_seq", 0) or 0)
        if ev_seq != self._last_event_seq:
            self._last_event_seq = ev_seq
            self.event_log.set_events(snap.get("events") or [], seq=ev_seq)

        elapsed = float(snap.get("elapsed_s", 0.0) or 0.0)
        self._elapsed_label.setText(f"Session {format_elapsed(elapsed)}")

        # Top-bar FPS chip ----------------------------------------------
        if state == STATE_RUNNING:
            if frames > 0:
                self._fps_chip.set_state(f"{fps:.1f} FPS", "accent")
            else:
                self._fps_chip.set_state("— FPS", "starting")
        elif state == STATE_PAUSED:
            self._fps_chip.set_state(f"{fps:.1f} FPS", "paused")
        elif state == STATE_STARTING:
            self._fps_chip.set_state("— FPS", "starting")
        else:
            self._fps_chip.set_state("-- FPS", "idle")

        # Model chip (reflect resolved device once loaded) ---------------
        self._update_model_chip()

        # Exhibition metrics strip ---------------------------------------
        if self._exhibition:
            self._update_expo_metrics(snap, cfg, state)

    def _update_expo_metrics(self, snap: dict, cfg: AppConfig, state: str) -> None:
        visible = int(snap.get("visible", 0))
        lost = int(snap.get("lost", 0))
        frames = int(snap.get("frames_processed", 0))
        fps = float(snap.get("fps", 0.0) or 0.0)
        latency = float(snap.get("avg_latency_ms", 0.0) or 0.0)
        crossing = snap.get("crossing") or {}
        elapsed = float(snap.get("elapsed_s", 0.0) or 0.0)

        sep = " <span style='color:#3B5068'>&nbsp;·&nbsp;</span> "
        parts = [
            f"<span style='color:#7E8FA4'>OBJECTS NOW</span> "
            f"<span style='color:#22D3EE'>{format_int(visible)}</span>",
            f"<span style='color:#7E8FA4'>UNIQUE TRACKS</span> {format_int(snap.get('unique_tracks', 0))}",
            f"<span style='color:#7E8FA4'>DETECTIONS</span> {format_int(snap.get('detections_total', 0))}",
            f"<span style='color:#7E8FA4'>FPS</span> "
            + (f"{fps:.1f}" if frames > 0 else "—"),
        ]
        if cfg.line_enabled and crossing:
            if crossing.get("orientation") == "vertical":
                parts.append(
                    f"<span style='color:#7E8FA4'>RIGHT →</span> {int(crossing.get('right', 0))} "
                    f"<span style='color:#7E8FA4'>LEFT ←</span> {int(crossing.get('left', 0))}"
                )
            else:
                parts.append(
                    f"<span style='color:#7E8FA4'>DOWN ↓</span> {int(crossing.get('down', 0))} "
                    f"<span style='color:#7E8FA4'>UP ↑</span> {int(crossing.get('up', 0))}"
                )
        else:
            parts.append("<span style='color:#7E8FA4'>LINE COUNTING OFF</span>")
        parts.append(
            f"<span style='color:#7E8FA4'>AVG INFER</span> "
            + (f"{latency:.0f} ms" if frames > 0 else "—")
        )
        parts.append(
            f"<span style='color:#7E8FA4'>SESSION</span> {format_elapsed(elapsed)}"
        )
        if state == STATE_PAUSED:
            parts.insert(
                0, "<span style='color:#FBBF24; font-weight:800'>PAUSED</span>"
            )
        elif state == STATE_STARTING:
            parts.insert(
                0, "<span style='color:#FBBF24; font-weight:800'>STARTING…</span>"
            )
        html = sep.join(parts)
        if self._expo_metrics_label.text() != html:
            self._expo_metrics_label.setText(html)

    def _update_model_chip(self) -> None:
        cfg = self.pipeline.config
        dev = ""
        try:
            det = self.pipeline.detector
            if (
                det is not None
                and getattr(det, "ready", False)
                and getattr(det, "device", None)
            ):
                dev = str(det.device)
            else:
                dev = str(cfg.device_for_inference())
        except Exception:
            dev = "cpu"
        dev_txt = dev.upper()
        if dev_txt.startswith("CUDA"):
            dev_txt = "CUDA"
        text = f"{model_label(cfg.model_path)} · {dev_txt}"
        self._model_chip.set_state(text, "neutral")
        self._model_chip.setToolTip(
            f"{cfg.model_path} · inference {cfg.imgsz} px · conf {cfg.conf:.2f} · IoU {cfg.iou:.2f} · "
            f"{len(cfg.enabled_classes)} classes · device {dev}"
        )

    # ------------------------------------------------------------------
    # Config <-> UI sync
    # ------------------------------------------------------------------
    def _apply_and_save(self, cfg: AppConfig) -> bool:
        """Persist config and hot-apply it; returns True if the session restarted."""
        self.cfg = cfg.copy()
        try:
            self.cfg.save()
        except OSError as exc:
            log.warning("Could not save settings: %s", exc)
            self._toast.show_message("error", f"Could not save settings: {exc}")
        restarted = False
        try:
            restarted = bool(self.pipeline.apply_config(self.cfg))
        except Exception as exc:  # pragma: no cover - defensive
            log.exception("apply_config failed")
            self._toast.show_message("error", f"Could not apply settings: {exc}")
        self._sync_config_ui()
        return restarted

    def _sync_config_ui(self) -> None:
        cfg = self.pipeline.config
        self.cfg = cfg.copy()
        # Overlay toggle chips
        for key, btn in self._toggle_buttons.items():
            btn.blockSignals(True)
            btn.setChecked(bool(getattr(cfg, key)))
            btn.blockSignals(False)
        # Mode buttons
        self._sync_mode_buttons()
        # Source chip + selector
        self._source_chip.set_state(self._source_text(cfg), "neutral")
        self._sync_source_combo_selection()
        self._update_model_chip()
        self._update_frame_tile()
        if self._exhibition:
            self._update_expo_metrics(
                self.pipeline.stats_snapshot(), cfg, self.pipeline.state
            )

    def _source_text(self, cfg: AppConfig) -> str:
        if cfg.source_type == "camera":
            for cam in self._cameras:
                if cam.index == cfg.camera_index and cam.name:
                    return f"Camera {cfg.camera_index}"
            return f"Camera {cfg.camera_index}"
        if cfg.is_sample_video():
            return "Demo clip"
        return Path(cfg.video_path).name or "Video file"

    def _sync_mode_buttons(self) -> None:
        for btn, target in ((self._studio_btn, False), (self._expo_btn, True)):
            btn.blockSignals(True)
            btn.setChecked(target == self._exhibition)
            btn.blockSignals(False)

    def _update_controls_state(self) -> None:
        state = self.pipeline.state
        active = state in (STATE_RUNNING, STATE_PAUSED)
        recording = bool(self.pipeline.recording_active)

        self._start_btn.setEnabled(state in (STATE_IDLE, STATE_ERROR, STATE_ENDED))
        self._start_btn.setText(
            " Start" if state not in (STATE_ERROR, STATE_ENDED) else " Start"
        )
        self._stop_btn.setEnabled(
            state in (STATE_STARTING, STATE_RUNNING, STATE_PAUSED)
        )
        self._pause_btn.setEnabled(state in (STATE_RUNNING, STATE_PAUSED))

        if state == STATE_PAUSED:
            self._pause_btn.setText(" Resume")
            self._pause_btn.setIcon(theme.icon("play", TEXT_SOFT, 14, FAINT))
        else:
            self._pause_btn.setText(" Pause")
            self._pause_btn.setIcon(theme.icon("pause", TEXT_SOFT, 14, FAINT))
        self._pause_btn.setIconSize(QSize(14, 14))

        self._record_btn.setEnabled(state in (STATE_RUNNING, STATE_PAUSED) or recording)
        self._record_btn.setProperty("recording_live", "true" if recording else "false")
        self._reset_btn.setEnabled(active)
        self._split_btn.setEnabled(True)
        self._update_recording_ui(recording)

    def _update_recording_ui(self, active: bool) -> None:
        if active:
            changed = self._record_btn.property("variant") != "rec"
            self._record_btn.setText(" Stop REC")
            self._record_btn.setIcon(theme.icon("stop", "#FFE4E8", 14))
            self._record_btn.setToolTip("Stop recording and save the video file (R)")
            if changed:
                theme.set_variant(self._record_btn, "rec")
        else:
            changed = self._record_btn.property("variant") != "outline"
            self._record_btn.setText(" Record")
            self._record_btn.setIcon(theme.icon("record", "#FB7185", 15, FAINT))
            self._record_btn.setToolTip(
                "Record annotated MP4 video to outputs/recordings (R)"
            )
            if changed:
                theme.set_variant(self._record_btn, "outline")
        self._record_btn.setIconSize(QSize(14, 14) if active else QSize(15, 15))

    # ------------------------------------------------------------------
    # Source selector
    # ------------------------------------------------------------------
    def _refresh_cameras(self) -> None:
        try:
            self._cameras = list_cameras()
        except Exception as exc:  # pragma: no cover - hardware dependent
            log.warning("Camera enumeration failed: %s", exc)
            self._cameras = []

    def _populate_source_combo(self) -> None:
        cfg = self.pipeline.config
        self._refresh_cameras()
        combo = self.source_combo
        combo.blockSignals(True)
        combo.clear()
        for cam in self._cameras:
            label = (
                f"Camera {cam.index} — {cam.name}"
                if cam.name
                else f"Camera {cam.index}"
            )
            combo.addItem(label, ("camera", int(cam.index)))
        if cfg.source_type == "camera" and all(
            c.index != cfg.camera_index for c in self._cameras
        ):
            combo.addItem(
                f"Camera {cfg.camera_index} (not detected)",
                ("camera", int(cfg.camera_index)),
            )
        combo.addItem("Demo clip — sample video", ("demo", SAMPLE_VIDEO_REL))
        if cfg.source_type == "video" and not cfg.is_sample_video():
            combo.addItem(
                f"Video file — {Path(cfg.video_path).name}", ("video", cfg.video_path)
            )
        combo.addItem("Choose video file…", ("choose", None))
        combo.blockSignals(False)
        self._sync_source_combo_selection()

    def _sync_source_combo_selection(self) -> None:
        cfg = self.pipeline.config
        if cfg.source_type == "camera":
            target = ("camera", int(cfg.camera_index))
        elif cfg.is_sample_video():
            target = ("demo", SAMPLE_VIDEO_REL)
        else:
            target = ("video", cfg.video_path)
        idx = _find_combo_data(self.source_combo, target)
        if idx < 0:
            # Add a custom video entry dynamically.
            self.source_combo.blockSignals(True)
            label = (
                f"Video file — {Path(cfg.video_path).name}"
                if cfg.source_type == "video"
                else f"Camera {cfg.camera_index}"
            )
            self.source_combo.insertItem(0, label, target)
            idx = 0
            self.source_combo.blockSignals(False)
        self.source_combo.blockSignals(True)
        self.source_combo.setCurrentIndex(idx)
        self.source_combo.blockSignals(False)

    def _on_source_combo_activated(self, index: int) -> None:
        data = self.source_combo.itemData(index)
        if not data:
            return
        kind, value = data
        if kind == "choose":
            self._populate_source_combo()
            path, _ = QFileDialog.getOpenFileName(
                self,
                "Choose video file",
                str(PROJECT_ROOT),
                "Video files (*.mp4 *.avi *.mov *.mkv *.webm *.m4v);;All files (*)",
            )
            if not path:
                return
            try:
                p = Path(path).resolve()
                try:
                    stored = p.relative_to(PROJECT_ROOT.resolve()).as_posix()
                except ValueError:
                    stored = str(p)
            except Exception:
                stored = path
            cfg = self.pipeline.config.copy()
            cfg.source_type = "video"
            cfg.video_path = stored
            cfg.loop_video = True
            self._apply_and_save(cfg)
            self._populate_source_combo()
            return
        cfg = self.pipeline.config.copy()
        if kind == "camera":
            cfg.source_type = "camera"
            cfg.camera_index = int(value)
        elif kind == "demo":
            cfg.source_type = "video"
            cfg.video_path = SAMPLE_VIDEO_REL
            cfg.loop_video = True
        elif kind == "video":
            cfg.source_type = "video"
            cfg.video_path = str(value)
            cfg.loop_video = True
        else:
            return
        self._apply_and_save(cfg)
        self._populate_source_combo()

    def _start_demo(self) -> None:
        cfg = self.pipeline.config.copy()
        already = (
            cfg.source_type == "video" and cfg.is_sample_video() and cfg.loop_video
        )
        if not already:
            cfg.source_type = "video"
            cfg.video_path = SAMPLE_VIDEO_REL
            cfg.loop_video = True
            self._apply_and_save(cfg)
            self._populate_source_combo()
        if (
            self.pipeline.state in (STATE_IDLE, STATE_ERROR, STATE_ENDED)
            or not self.pipeline.is_active
        ):
            if self.pipeline.state != STATE_STARTING:
                self.pipeline.start()
        self._refresh_analytics()

    # ------------------------------------------------------------------
    # Button handlers
    # ------------------------------------------------------------------
    def _on_start_clicked(self) -> None:
        if self.pipeline.state in (STATE_IDLE, STATE_ERROR, STATE_ENDED):
            self.pipeline.start()

    def _on_stop_clicked(self) -> None:
        self.pipeline.stop()
        self._refresh_analytics()

    def _on_pause_clicked(self) -> None:
        if self.pipeline.state in (STATE_RUNNING, STATE_PAUSED):
            self.pipeline.toggle_pause()

    def _on_snapshot_clicked(self) -> None:
        if self.pipeline.state == STATE_STARTING:
            self._toast.show_message(
                "info", "Still starting — the first frame will be saved as a snapshot."
            )
        self.pipeline.request_snapshot()

    def _on_record_clicked(self) -> None:
        if self.pipeline.recording_active:
            self.pipeline.set_recording(False)
        elif self.pipeline.state in (STATE_RUNNING, STATE_PAUSED):
            self.pipeline.set_recording(True)
        else:
            self._toast.show_message("warn", "Start detection before recording.")

    def _on_reset_clicked(self) -> None:
        if self.pipeline.state in (STATE_RUNNING, STATE_PAUSED):
            ok = self.pipeline.reset_session_stats()
            if ok:
                self._last_event_seq = -1
                self.event_log.set_events([], seq=-1)
                self._refresh_analytics()
        elif self.pipeline.state in (STATE_ERROR, STATE_ENDED):
            self._toast.show_message(
                "warn", "Session is not active — press Start to begin fresh."
            )
        else:
            self._toast.show_message(
                "warn", "Nothing to reset yet — start detection first."
            )

    def _on_toggle_chip(self, key: str, checked: bool) -> None:
        cfg = self.pipeline.config.copy()
        setattr(cfg, key, bool(checked))
        self._apply_and_save(cfg)
        self._force_repaint_canvas()

    def _force_repaint_canvas(self) -> None:
        # Display preferences hot-apply; next frame reflects them. If paused,
        # re-render the last processed frame on resume, so just update now.
        self.canvas.update()
        self._refresh_analytics()

    def _on_split_toggled(self, checked: bool) -> None:
        self.canvas.set_split(bool(checked))
        self._split_btn.setIcon(
            theme.icon("split", ACCENT if checked else TEXT_SOFT, 15)
        )
        self._frame_dirty = True

    def _on_export_csv(self) -> None:
        try:
            snap = self.pipeline.stats_snapshot()
            history = snap.get("history") or []
            if not history:
                self._toast.show_message(
                    "warn", "No history samples yet — start detection first."
                )
                return
            path = export_history_csv(history)
            log.info("Exported CSV history: %s", path)
            self._toast.show_message(
                "info", f"CSV exported · {path.name} → outputs/exports"
            )
        except (RecorderError, OSError, ValueError) as exc:
            log.warning("CSV export failed: %s", exc)
            self._toast.show_message("error", f"CSV export failed: {exc}")
        except Exception as exc:  # pragma: no cover - defensive
            log.exception("CSV export failed")
            self._toast.show_message("error", f"CSV export failed: {exc}")

    def _on_export_json(self) -> None:
        try:
            exported = self.pipeline.export_snapshot()
            if not exported.get("frames_processed") and not exported.get("events"):
                self._toast.show_message(
                    "warn", "No session data yet — start detection first."
                )
                return
            path = export_session_json(exported)
            log.info("Exported JSON snapshot: %s", path)
            self._toast.show_message(
                "info", f"JSON exported · {path.name} → outputs/exports"
            )
        except (RecorderError, OSError, ValueError) as exc:
            log.warning("JSON export failed: %s", exc)
            self._toast.show_message("error", f"JSON export failed: {exc}")
        except Exception as exc:  # pragma: no cover - defensive
            log.exception("JSON export failed")
            self._toast.show_message("error", f"JSON export failed: {exc}")

    def _open_settings(self) -> None:
        if self._settings_open:
            return
        self._settings_open = True
        try:
            dlg = SettingsDialog(self.pipeline.config.copy(), self)
            if dlg.exec() == QDialog.DialogCode.Accepted:
                new_cfg = dlg.result_config()
                if new_cfg is not None:
                    self._apply_and_save(new_cfg)
                    self._populate_source_combo()
                    self._refresh_analytics()
                    # A source/model change restarts automatically and shows its own
                    # state; otherwise confirm the hot-applied settings.
                    if self.pipeline.state not in (STATE_STARTING,):
                        self._toast.show_message("info", "Settings saved and applied.")
        except Exception as exc:  # pragma: no cover - defensive
            log.exception("Settings dialog failed")
            self._toast.show_message("error", f"Could not open settings: {exc}")
        finally:
            self._settings_open = False

    def _open_help(self) -> None:
        if self._help_dialog is not None and self._help_dialog.isVisible():
            self._help_dialog.raise_()
            return
        dlg = HelpDialog(self)
        self._help_dialog = dlg
        dlg.exec()
        self._help_dialog = None

    # ------------------------------------------------------------------
    # Exhibition mode / sidebar
    # ------------------------------------------------------------------
    def _set_exhibition(self, on: bool) -> None:
        on = bool(on)
        if on == self._exhibition:
            self._sync_mode_buttons()
            return
        prev_state = self.pipeline.state
        self._exhibition = on

        # Persist the flag and hot-apply rendering options (bigger labels,
        # all overlays forced on in Exhibition). Not a restart trigger.
        cfg = self.pipeline.config.copy()
        cfg.exhibition = on
        self.cfg = cfg
        try:
            cfg.save()
        except OSError as exc:
            log.warning("Could not save exhibition flag: %s", exc)
        try:
            self.pipeline.apply_config(cfg)
        except Exception as exc:  # pragma: no cover - defensive
            log.exception("Could not apply exhibition mode")
            self._toast.show_message("error", f"Could not apply exhibition mode: {exc}")

        self._apply_mode_visibility(on)
        self._sync_config_ui()

        if on:
            self._pre_expo_geometry = self.geometry()
            self._was_maximized = self.isMaximized()
            self.setWindowTitle(f"{__app_name__} — Exhibition Mode")
            self.showFullScreen()
        else:
            self.setWindowTitle(WINDOW_TITLE)
            if self._split_btn.isChecked():
                self._split_btn.setChecked(False)
                self.canvas.set_split(False)
            self.showNormal()
            if self._was_maximized:
                self.showMaximized()
            elif self._pre_expo_geometry is not None:
                self.setGeometry(self._pre_expo_geometry)
            self._pre_expo_geometry = None

        self._update_overlay(self.pipeline.state)
        self._update_controls_state()
        self._refresh_analytics()
        self._sync_toast_offset()
        QTimer.singleShot(0, self._sync_toast_offset)
        if on and prev_state == STATE_IDLE and self.pipeline.state == STATE_IDLE:
            # One-key presentation: entering Exhibition from idle starts the
            # current source immediately.
            self.pipeline.start()

    def _apply_mode_visibility(self, on: bool) -> None:
        show_studio_side = (not on) and (not self._sidebar_collapsed)
        self.sidebar.setVisible(show_studio_side)
        self.rail.setVisible((not on) and self._sidebar_collapsed)
        self.expo_panel.setVisible(on)
        # Top bar
        self._source_chip.setVisible(not on)
        self._model_chip.setVisible(not on)
        self._mode_box.setVisible(not on)
        self._top_settings_btn.setVisible(not on)
        self._top_help_btn.setVisible(not on)
        self._exit_expo_btn.setVisible(on)
        # Bottom bar
        self._lead_spacer.setVisible(on)
        for w in self._studio_only:
            w.setVisible(not on)
        self._split_btn.setVisible(on)
        if on:
            self._split_btn.setIcon(
                theme.icon(
                    "split", ACCENT if self._split_btn.isChecked() else TEXT_SOFT, 15
                )
            )

    def _sync_toast_offset(self) -> None:
        """Keep toasts clear of the exhibition metrics strip / bottom bar."""
        if not hasattr(self, "_toast"):
            return
        offset = (self.expo_panel.height() + 10) if self._exhibition else 0
        self._toast.set_extra_bottom(offset)
        self._toast.reposition()

    def _set_sidebar_collapsed(self, collapsed: bool) -> None:
        self._sidebar_collapsed = bool(collapsed)
        if self._exhibition:
            return
        self.sidebar.setVisible(not self._sidebar_collapsed)
        self.rail.setVisible(self._sidebar_collapsed)

    # ------------------------------------------------------------------
    # Qt events
    # ------------------------------------------------------------------
    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if hasattr(self, "_toast"):
            self._sync_toast_offset()

    def keyPressEvent(self, event) -> None:  # noqa: N802
        # Esc fallback in case a shortcut is swallowed while in Exhibition.
        if event.key() == Qt.Key.Key_Escape and self._exhibition:
            self._set_exhibition(False)
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event) -> None:  # noqa: N802
        log.info("Closing VisionTrack AI")
        try:
            self._frame_timer.stop()
            self._stats_timer.stop()
        except Exception:
            pass
        try:
            # Keep the user's current source/overlay settings on disk.
            self.pipeline.config.save()
        except Exception as exc:  # pragma: no cover - non fatal
            log.warning("Could not save config on exit: %s", exc)
        try:
            self.pipeline.shutdown()
        except Exception:
            log.exception("Pipeline shutdown failed")
        try:
            if self._toast is not None:
                self._toast.hide()
        except Exception:
            pass
        event.accept()


class QSpacer(QWidget):
    """Zero-size anchor widget used to locate the bar's stretch boundary."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setFixedSize(0, 0)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
