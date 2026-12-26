"""Settings dialog: grouped, validated editor for every AppConfig field."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QSize, QUrl, Qt, Signal
from PySide6.QtGui import QDesktopServices, QFont
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .config import (
    ALLOWED_IMGSZ,
    COCO_CLASSES,
    CONFIG_VERSION,
    EVERYDAY_CLASSES,
    EVERYDAY_NAMES,
    PROJECT_ROOT,
    SAMPLE_VIDEO,
    SAMPLE_VIDEO_REL,
    TARGET_FPS_CHOICES,
    AppConfig,
    default_classes_for_catalog,
    imgsz_label,
    model_label,
)
from .detector import available_devices, read_model_classes
from .recorder import ensure_output_dirs
from .sources import CameraInfo, SourceError, list_cameras, probe_video
from .widgets import hline, make_label

log = logging.getLogger("visiontrack.settings")


# --------------------------------------------------------------------------
# Small reusable field widgets
# --------------------------------------------------------------------------
class SliderField(QWidget):
    """Horizontal slider + live formatted value readout."""

    valueChanged = Signal(int)

    def __init__(
        self,
        lo: int,
        hi: int,
        value: int,
        fmt,
        parent: QWidget | None = None,
        *,
        step: int = 1,
        page: int | None = None,
    ):
        super().__init__(parent)
        self._fmt = fmt
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(12)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(lo, hi)
        self.slider.setSingleStep(step)
        self.slider.setPageStep(page if page is not None else max(1, (hi - lo) // 10))
        self.slider.setValue(max(lo, min(hi, int(value))))
        self.slider.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed
        )
        lay.addWidget(self.slider, 1)
        self.readout = QLabel(fmt(self.slider.value()))
        self.readout.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.readout.setFixedWidth(92)
        self.readout.setStyleSheet(
            "color: #22D3EE; font-weight: 700; font-size: 9.5pt; background: transparent;"
        )
        lay.addWidget(self.readout, 0)
        self.slider.valueChanged.connect(self._on_change)

    def _on_change(self, value: int) -> None:
        self.readout.setText(self._fmt(value))
        self.valueChanged.emit(value)

    def value(self) -> int:
        return int(self.slider.value())

    def setValue(self, value: int) -> None:
        self.slider.setValue(int(value))

    def slider_widget(self) -> QSlider:
        return self.slider


def _add_field(
    grid: QGridLayout,
    row: int,
    label: str,
    control: QWidget,
    hint: str | None = None,
    tooltip: str | None = None,
) -> int:
    lbl = make_label(label, "fieldLabel")
    lbl.setMinimumWidth(178)
    lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
    lbl.setContentsMargins(0, 8, 14, 0)
    if tooltip:
        lbl.setToolTip(tooltip)
        control.setToolTip(tooltip)
    grid.addWidget(lbl, row, 0, Qt.AlignmentFlag.AlignTop)
    if hint:
        box = QWidget()
        v = QVBoxLayout(box)
        v.setContentsMargins(0, 0, 0, 2)
        v.setSpacing(5)
        v.addWidget(control)
        h = make_label(hint, "hint", wrap=True)
        v.addWidget(h)
        grid.addWidget(box, row, 1)
    else:
        grid.addWidget(control, row, 1)
    return row + 1


def _make_card(
    title: str | None = None, subtitle: str | None = None
) -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setProperty("variant", "card")
    lay = QVBoxLayout(frame)
    lay.setContentsMargins(16, 14, 16, 15)
    lay.setSpacing(10)
    if title:
        head = QLabel(title.upper())
        head.setProperty("role", "section")
        lay.addWidget(head)
        if subtitle:
            sub = make_label(subtitle, "cardSub", wrap=True)
            lay.addWidget(sub)
    return frame, lay


def _make_grid() -> QGridLayout:
    grid = QGridLayout()
    grid.setContentsMargins(0, 4, 0, 0)
    grid.setHorizontalSpacing(10)
    grid.setVerticalSpacing(12)
    grid.setColumnStretch(1, 1)
    grid.setColumnMinimumWidth(0, 190)
    return grid


def _page_header(title: str, subtitle: str) -> QVBoxLayout:
    lay = QVBoxLayout()
    lay.setContentsMargins(0, 0, 8, 10)
    lay.setSpacing(4)
    t = QLabel(title)
    t.setProperty("role", "pageTitle")
    s = make_label(subtitle, "pageSub", wrap=True)
    lay.addWidget(t)
    lay.addWidget(s)
    return lay


class _Page(QWidget):
    """A scrollable settings page with comfortable padding."""

    def __init__(self, title: str, subtitle: str):
        super().__init__()
        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        inner = QWidget()
        self.body = QVBoxLayout(inner)
        self.body.setContentsMargins(24, 20, 22, 22)
        self.body.setSpacing(14)
        self.body.addLayout(_page_header(title, subtitle))
        self.body.addStretch(1)
        self.scroll.setWidget(inner)
        outer.addWidget(self.scroll)

    def add(self, widget: QWidget) -> None:
        # insert before the trailing stretch
        self.body.insertWidget(self.body.count() - 1, widget)


# --------------------------------------------------------------------------
# Settings dialog
# --------------------------------------------------------------------------
class SettingsDialog(QDialog):
    def __init__(self, config: AppConfig, parent: QWidget | None = None):
        super().__init__(parent)
        self.setWindowTitle("Settings — VisionTrack AI")
        self.setModal(True)
        self.setMinimumSize(860, 600)
        self.resize(920, 680)
        self._initial = config.copy()
        self._result: AppConfig | None = None
        self._cameras: list[CameraInfo] = []
        self._sliders: dict[str, SliderField] = {}
        # Class catalog currently shown (may differ from COCO for custom models).
        self._class_catalog: list[str] = list(COCO_CLASSES)
        self._class_states: list[bool] = [
            i in set(EVERYDAY_CLASSES) for i in range(len(COCO_CLASSES))
        ]
        self._show_all_classes = False
        self._class_checks: list[tuple[int, QCheckBox]] = []

        self._build()
        self._populate_devices()
        self._refresh_cameras(select_index=self._initial.camera_index, quiet=True)
        self._load_widgets(self._initial)
        self._update_class_count()
        self._update_source_controls()
        self._update_source_info()

    # -- public ---------------------------------------------------------
    def result_config(self) -> AppConfig | None:
        return self._result

    # -- layout ---------------------------------------------------------
    def _build(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Header ---------------------------------------------------------
        header = QFrame()
        header.setObjectName("DialogHeader")
        hl = QHBoxLayout(header)
        hl.setContentsMargins(22, 14, 16, 14)
        hl.setSpacing(10)
        mark = theme.LogoMark(size=34)
        hl.addWidget(mark)
        titles = QVBoxLayout()
        titles.setSpacing(0)
        t = QLabel("Settings")
        t.setProperty("role", "brand")
        titles.addWidget(t)
        s = make_label("Tune detection, tracking, camera source and outputs", "cardSub")
        titles.addWidget(s)
        hl.addLayout(titles)
        hl.addStretch(1)
        close_btn = QPushButton()
        close_btn.setProperty("variant", "icon")
        close_btn.setFixedSize(34, 34)
        close_btn.setIcon(theme.icon("close", theme.MUTED, 16))
        close_btn.setIconSize(QSize(16, 16))
        close_btn.setToolTip("Close without saving (Esc)")
        close_btn.clicked.connect(self.reject)
        hl.addWidget(close_btn)
        root.addWidget(header)

        # Body ------------------------------------------------------------
        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)

        nav_box = QFrame()
        nav_box.setObjectName("SettingsNavBox")
        nav_box.setFixedWidth(208)
        nl = QVBoxLayout(nav_box)
        nl.setContentsMargins(12, 14, 12, 12)
        nl.setSpacing(6)
        nav_title = QLabel("SECTIONS")
        nav_title.setProperty("role", "section")
        nav_title.setContentsMargins(8, 0, 0, 2)
        nl.addWidget(nav_title)
        self.nav = QListWidget()
        self.nav.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.nav.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        nl.addWidget(self.nav, 1)
        nav_hint = make_label(
            "Settings are stored locally in config/settings.json.",
            "hint",
            wrap=True,
        )
        nav_hint.setContentsMargins(8, 0, 8, 2)
        nl.addWidget(nav_hint)
        body.addWidget(nav_box)

        self.stack = QStackedWidget()
        body.addWidget(self.stack, 1)
        root.addLayout(body, 1)

        # Pages -----------------------------------------------------------
        self._pages: list[_Page] = []
        detection = _Page(
            "Detection",
            "Model, inference device and thresholds. Lower resolution is faster on CPU; changing detection parameters restarts tracking IDs.",
        )
        self._build_detection_page(detection)
        self._add_page("Detection", detection, "reticle")

        classes = _Page(
            "Object classes",
            "Everyday objects (people, vehicles, bags, tableware, furniture, electronics, appliances) are enabled by default. The list follows the selected model, so custom-trained models show their own classes.",
        )
        self._build_classes_page(classes)
        self._add_page("Classes", classes, "check")

        tracking = _Page(
            "Tracking & Motion",
            "ByteTrack links per-frame detections into persistent IDs. Trails, arrows and crossing counts are image-plane estimates.",
        )
        self._build_tracking_page(tracking)
        self._add_page("Tracking & Motion", tracking, "split")

        source = _Page(
            "Camera & Source",
            "Select a live camera or a local video file. The bundled demo clip works fully offline when no camera is available.",
        )
        self._build_source_page(source)
        self._add_page("Camera & Source", source, "camera")

        display = _Page(
            "Display & Output",
            "Choose what is drawn on the video. Snapshots, recordings, exports and logs are saved locally under the outputs folder.",
        )
        self._build_display_page(display)
        self._add_page("Display & Output", display, "folder")

        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.nav.setCurrentRow(0)

        # Footer ----------------------------------------------------------
        footer = QFrame()
        footer.setObjectName("DialogFooter")
        fl = QVBoxLayout(footer)
        fl.setContentsMargins(20, 10, 18, 12)
        fl.setSpacing(8)
        self._error_label = make_label("", "error", wrap=True)
        self._error_label.hide()
        fl.addWidget(self._error_label)
        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        restore_btn = QPushButton("Restore defaults")
        restore_btn.setProperty("variant", "ghost")
        restore_btn.setToolTip(
            "Reset every field to the built-in defaults (not saved until you apply)"
        )
        restore_btn.clicked.connect(self._restore_defaults)
        btn_row.addWidget(restore_btn)
        btn_row.addStretch(1)
        cancel_btn = QPushButton("Cancel")
        cancel_btn.setProperty("variant", "outline")
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)
        self._apply_btn = QPushButton("Apply settings")
        self._apply_btn.setProperty("variant", "primary")
        self._apply_btn.setDefault(True)
        self._apply_btn.setAutoDefault(True)
        self._apply_btn.setIcon(theme.icon("check", "#04151C", 15))
        self._apply_btn.clicked.connect(self._on_apply)
        btn_row.addWidget(self._apply_btn)
        fl.addLayout(btn_row)
        root.addWidget(footer)

    def _add_page(self, name: str, page: _Page, icon_name: str) -> None:
        self._pages.append(page)
        self.stack.addWidget(page)
        self.nav.addItem(name)
        item = self.nav.item(self.nav.count() - 1)
        item.setIcon(theme.icon(icon_name, theme.MUTED, 16))
        item.setSizeHint(QSize(170, 40))

    # -- Detection page -------------------------------------------------
    def _build_detection_page(self, page: _Page) -> None:
        card, lay = _make_card("Model & device")
        grid = _make_grid()
        self._model_preset = QComboBox()
        self._populate_model_presets()
        self._model_preset.activated.connect(self._on_model_preset_activated)
        r = _add_field(
            grid,
            0,
            "Bundled model",
            self._model_preset,
            "Weights already installed in the project folder. YOLO11n is fastest for live CPU video; YOLO11s is more accurate on small objects but roughly 2–3× slower on CPU.",
        )
        self._model_edit = QLineEdit()
        self._model_edit.setPlaceholderText("yolo11n.pt")
        self._model_edit.setClearButtonEnabled(False)
        self._model_edit.editingFinished.connect(self._on_model_path_changed)
        browse_model = QPushButton("Browse…")
        browse_model.setProperty("variant", "outline")
        browse_model.setIcon(theme.icon("folder", theme.TEXT_SOFT, 15))
        browse_model.clicked.connect(self._browse_model)
        row_w = QWidget()
        rl = QHBoxLayout(row_w)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(8)
        rl.addWidget(self._model_edit, 1)
        rl.addWidget(browse_model)
        r = _add_field(
            grid,
            r,
            "Model weights",
            row_w,
            "Path to a local YOLO weights file (relative to the project or absolute) — the stock COCO model or a custom-trained one. Nothing is downloaded at runtime.",
        )
        self._model_info = make_label("80 COCO classes.", "hint", wrap=True)
        r = _add_field(grid, r, "Model classes", self._model_info)
        self._device_combo = QComboBox()
        r = _add_field(
            grid,
            r,
            "Inference device",
            self._device_combo,
            "Auto uses CUDA when a compatible GPU is present, otherwise CPU. This machine runs on CPU.",
        )
        lay.addLayout(grid)
        page.add(card)
        # Keep a reference to the detection page for programmatic navigation.
        self._detection_page = page

        card, lay = _make_card("Inference parameters")
        grid = _make_grid()
        self._imgsz_combo = QComboBox()
        for size in ALLOWED_IMGSZ:
            self._imgsz_combo.addItem(imgsz_label(size), int(size))
        r = _add_field(
            grid,
            0,
            "Processing resolution",
            self._imgsz_combo,
            "Inference size (letterboxed). Boxes and track centres are mapped back to full source pixels. 416 px balances speed and accuracy on CPU.",
        )
        self._fps_combo = QComboBox()
        for fps in TARGET_FPS_CHOICES:
            text = (
                "Maximum — process every available frame"
                if fps <= 0
                else f"{fps:g} fps cap"
            )
            self._fps_combo.addItem(text, float(fps))
        r = _add_field(
            grid,
            r,
            "Target processing rate",
            self._fps_combo,
            "Caps inference rate independently of the camera frame rate. Video files are read natively and frames are skipped when capped.",
        )
        conf_slider = SliderField(1, 99, 35, lambda v: f"{v / 100:.2f}")
        self._sliders["conf"] = conf_slider
        r = _add_field(
            grid,
            r,
            "Confidence threshold",
            conf_slider,
            "Detections scoring below this value are discarded. Raise it to reduce false positives; lower it to catch fainter objects.",
        )
        iou_slider = SliderField(5, 95, 45, lambda v: f"{v / 100:.2f}")
        self._sliders["iou"] = iou_slider
        r = _add_field(
            grid,
            r,
            "IoU threshold (NMS)",
            iou_slider,
            "Non-maximum suppression overlap threshold. Lower values suppress overlapping duplicate boxes more aggressively.",
        )
        lay.addLayout(grid)
        page.add(card)

    def _populate_devices(self) -> None:
        self._device_combo.clear()
        try:
            devices = available_devices()
        except Exception:
            devices = [("auto", "Auto (CPU)"), ("cpu", "CPU")]
        present = {key for key, _ in devices}
        for key, label in devices:
            self._device_combo.addItem(label, key)
        if self._initial.device not in present:
            self._device_combo.addItem(
                f"{self._initial.device.upper()} (requested — unavailable, falls back to CPU)",
                self._initial.device,
            )

    # -- Model catalog helpers ------------------------------------------
    _MODEL_HINTS = {
        "yolo11n": "fast real-time (recommended on CPU)",
        "yolo11s": "higher accuracy, slower on CPU",
        "yolo11m": "high accuracy, needs a GPU for live video",
        "yolo11l": "very high accuracy, needs a GPU",
        "yolo11x": "maximum accuracy, needs a GPU",
    }

    def _populate_model_presets(self) -> None:
        self._model_preset.blockSignals(True)
        self._model_preset.clear()
        try:
            files = [p for p in PROJECT_ROOT.glob("*.pt") if p.is_file()]
        except OSError:
            files = []
        order = {"yolo11n.pt": 0, "yolo11s.pt": 1}
        files.sort(key=lambda p: (order.get(p.name.lower(), 9), p.name.lower()))
        for p in files:
            hint = self._MODEL_HINTS.get(p.stem.lower())
            label = model_label(p.name) + (f" — {hint}" if hint else " — local weights")
            self._model_preset.addItem(label, p.name)
        self._model_preset.addItem("Custom path (see Model weights below)…", None)
        self._model_preset.blockSignals(False)

    def _sync_model_preset(self) -> None:
        raw = self._model_edit.text().strip()
        target = raw
        try:
            p = AppConfig().resolve_path(raw).resolve()
            target = p.relative_to(PROJECT_ROOT.resolve()).as_posix()
        except Exception:
            pass
        idx = self._model_preset.findData(target)
        if idx < 0:
            idx = self._model_preset.findData(raw)
        if idx < 0:
            for i in range(self._model_preset.count() - 1, -1, -1):
                if self._model_preset.itemData(i) is None:
                    idx = i
                    break
        self._model_preset.blockSignals(True)
        self._model_preset.setCurrentIndex(max(0, idx))
        self._model_preset.blockSignals(False)

    def _on_model_preset_activated(self, index: int) -> None:
        data = self._model_preset.itemData(index)
        if not data:
            return
        if self._model_edit.text().strip() != str(data):
            self._model_edit.setText(str(data))
            self._on_model_path_changed()

    def _on_model_path_changed(self) -> None:
        raw = self._model_edit.text().strip()
        self._sync_model_preset()
        if not raw:
            self._update_model_info(None)
            return
        names = read_model_classes(raw)
        if names is None:
            self._update_model_info(None)
            return
        self._update_model_info(names)
        if names == self._class_catalog:
            return
        # Different model class list: reset the selection to that model's defaults.
        self._set_class_catalog(names, default_classes_for_catalog(names))

    def _set_class_catalog(self, names: list[str], enabled_ids: list[int]) -> None:
        self._class_catalog = [str(n) for n in names]
        enabled = set(int(i) for i in enabled_ids)
        self._class_states = [i in enabled for i in range(len(self._class_catalog))]
        self._show_all_classes = self._class_catalog != list(COCO_CLASSES)
        self._show_all_btn.blockSignals(True)
        self._show_all_btn.setChecked(self._show_all_classes)
        self._show_all_btn.setVisible(self._class_catalog == list(COCO_CLASSES))
        self._show_all_btn.blockSignals(False)
        self._rebuild_class_grid()
        self._apply_class_filter(self._class_filter.text())
        self._update_class_count()

    def _update_model_info(self, names: list[str] | None) -> None:
        if names is None:
            self._model_info.setText(
                "Could not read classes from this file — check the path or pick another .pt model."
            )
            self._model_info.setStyleSheet("color: #F87171;")
            return
        self._model_info.setStyleSheet("")
        if list(names) == list(COCO_CLASSES):
            self._model_info.setText(
                "80 COCO classes — everyday-object filter applied by default."
            )
        else:
            preview = ", ".join(names[:6]) + ("…" if len(names) > 6 else "")
            word = "class" if len(names) == 1 else "classes"
            self._model_info.setText(f"Custom model · {len(names)} {word}: {preview}")

    # -- Classes page ---------------------------------------------------
    def _build_classes_page(self, page: _Page) -> None:
        card, lay = _make_card(
            "Class filter",
            "Only checked classes are detected, tracked and counted. Unchecked classes are ignored before tracking, so they never appear as boxes or IDs.",
        )
        top = QHBoxLayout()
        top.setSpacing(8)
        self._class_count = QLabel("")
        self._class_count.setProperty("role", "value")
        top.addWidget(self._class_count)
        top.addStretch(1)
        self._class_filter = QLineEdit()
        self._class_filter.setPlaceholderText("Filter classes…")
        self._class_filter.setFixedWidth(190)
        self._class_filter.setClearButtonEnabled(True)
        self._class_filter.textChanged.connect(self._apply_class_filter)
        top.addWidget(self._class_filter)
        lay.addLayout(top)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        for label, tooltip, fn in (
            (
                "Everyday",
                "Enable everyday objects recognised in this model: people, vehicles, bags, tableware, furniture, electronics, appliances, personal items.",
                lambda: self._set_classes("everyday"),
            ),
            (
                "All",
                "Enable every class of the current model",
                lambda: self._set_classes("all"),
            ),
            ("None", "Disable all classes", lambda: self._set_classes("none")),
        ):
            b = QPushButton(label)
            b.setProperty("variant", "outline")
            b.setToolTip(tooltip)
            b.clicked.connect(fn)
            btn_row.addWidget(b)
        btn_row.addStretch(1)
        self._show_all_btn = QPushButton("Show all COCO classes")
        self._show_all_btn.setProperty("variant", "chip")
        self._show_all_btn.setCheckable(True)
        self._show_all_btn.setToolTip(
            "Also list non-everyday COCO classes (animals, airplanes, sports gear, food…) so they can be enabled manually."
        )
        self._show_all_btn.toggled.connect(self._on_show_all_toggled)
        btn_row.addWidget(self._show_all_btn)
        lay.addLayout(btn_row)
        lay.addWidget(hline())

        self._class_catalog_note = make_label("", "hint", wrap=True)
        lay.addWidget(self._class_catalog_note)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setMinimumHeight(280)
        scroll.setStyleSheet("QScrollArea { background: transparent; }")
        self._class_holder = QWidget()
        self._class_grid = QGridLayout(self._class_holder)
        self._class_grid.setContentsMargins(2, 6, 8, 6)
        self._class_grid.setHorizontalSpacing(16)
        self._class_grid.setVerticalSpacing(9)
        scroll.setWidget(self._class_holder)
        lay.addWidget(scroll, 1)

        self._class_warning = make_label(
            "Select at least one class so the detector has something to look for.",
            "error",
            wrap=True,
        )
        self._class_warning.hide()
        lay.addWidget(self._class_warning)
        page.add(card)
        self._rebuild_class_grid()

    def _rebuild_class_grid(self) -> None:
        grid = self._class_grid
        while grid.count():
            item = grid.takeAt(0)
            w = item.widget()
            if w is not None:
                w.setParent(None)
                w.deleteLater()
        self._class_checks = []
        is_coco = self._class_catalog == list(COCO_CLASSES)
        everyday_set = set(EVERYDAY_CLASSES)
        shown = [
            idx
            for idx in range(len(self._class_catalog))
            if self._show_all_classes or not is_coco or idx in everyday_set
        ]
        for pos, idx in enumerate(shown):
            name = self._class_catalog[idx]
            cb = QCheckBox(name)
            cb.setToolTip(
                f"COCO class {idx}: {name}" if is_coco else f"Model class {idx}: {name}"
            )
            cb.setChecked(bool(self._class_states[idx]))
            cb.toggled.connect(
                lambda checked, i=idx: self._on_class_toggled(i, checked)
            )
            self._class_checks.append((idx, cb))
            grid.addWidget(cb, pos // 3, pos % 3, Qt.AlignmentFlag.AlignLeft)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(2, 1)
        grid.setRowStretch(len(shown) // 3 + 1, 1)
        self._update_catalog_note()

    def _update_catalog_note(self) -> None:
        is_coco = self._class_catalog == list(COCO_CLASSES)
        if is_coco:
            if self._show_all_classes:
                self._class_catalog_note.setText(
                    "Showing all 80 COCO classes (including animals, airplanes, sports gear and food)."
                )
            else:
                self._class_catalog_note.setText(
                    "Everyday view: 40 useful classes shown. Other COCO classes (animals, airplanes, sports gear, food…) are hidden and stay disabled unless you press “All”."
                )
        else:
            self._class_catalog_note.setText(
                f"Custom model classes ({len(self._class_catalog)}). A custom-trained model can detect objects beyond COCO, such as stones or product parts — everything it knows is listed here."
            )

    def _on_show_all_toggled(self, checked: bool) -> None:
        self._show_all_classes = bool(checked)
        self._rebuild_class_grid()
        self._apply_class_filter(self._class_filter.text())
        self._update_class_count()

    def _apply_class_filter(self, text: str) -> None:
        needle = text.strip().lower()
        for idx, cb in self._class_checks:
            name = self._class_catalog[idx] if idx < len(self._class_catalog) else ""
            hay = f"{idx} {name}".lower()
            cb.setVisible(not needle or needle in hay)

    def _set_classes(self, mode: str) -> None:
        if mode == "all":
            chosen = set(range(len(self._class_catalog)))
        elif mode == "everyday":
            chosen = {
                i
                for i, name in enumerate(self._class_catalog)
                if name in EVERYDAY_NAMES
            }
        else:
            chosen = set()
        self._class_states = [i in chosen for i in range(len(self._class_catalog))]
        for idx, cb in self._class_checks:
            cb.blockSignals(True)
            cb.setChecked(idx in chosen)
            cb.blockSignals(False)
        self._update_class_count()

    def _on_class_toggled(self, idx: int, checked: bool) -> None:
        if 0 <= idx < len(self._class_states):
            self._class_states[idx] = bool(checked)
        self._update_class_count()

    def _update_class_count(self) -> None:
        total = len(self._class_catalog)
        states = self._class_states
        enabled = sum(1 for s in states[:total] if s)
        is_coco = self._class_catalog == list(COCO_CLASSES)
        if is_coco and not self._show_all_classes:
            shown_on = sum(1 for i in EVERYDAY_CLASSES if i < total and states[i])
            hidden_on = enabled - shown_on
            text = f"{shown_on} of {len(EVERYDAY_CLASSES)} everyday classes enabled"
            if hidden_on > 0:
                text += f" · {hidden_on} other COCO enabled"
        else:
            text = f"{enabled} of {total} classes enabled"
        self._class_count.setText(text)
        self._class_warning.setVisible(enabled == 0)
        self._class_count.setStyleSheet("color: #FBBF24;" if enabled == 0 else "")

    # -- Tracking & motion page -----------------------------------------
    def _build_tracking_page(self, page: _Page) -> None:
        card, lay = _make_card(
            "ByteTrack tracking",
            "ByteTrack associates detections frame-to-frame by motion and IoU. It is not a re-identification model: IDs can change after long occlusions or when an object leaves and re-enters.",
        )
        grid = _make_grid()
        self._sliders["track_buffer"] = SliderField(
            5, 120, 30, lambda v: f"{v} frames", step=5
        )
        r = _add_field(
            grid,
            0,
            "Track buffer",
            self._sliders["track_buffer"],
            "How many frames ByteTrack keeps a lost track eligible for re-association. Larger tolerates longer occlusions.",
        )
        self._sliders["forget_timeout"] = SliderField(
            3, 100, 20, lambda v: f"{v / 10:.1f} s", step=1
        )
        r = _add_field(
            grid,
            r,
            "Recently-lost display time",
            self._sliders["forget_timeout"],
            "How long a track that is no longer visible is still counted as 'recently lost' before its overlay is removed.",
        )
        self._sliders["motion_threshold"] = SliderField(
            2, 120, 12, lambda v: f"{v} px/s", step=1
        )
        r = _add_field(
            grid,
            r,
            "Motion threshold",
            self._sliders["motion_threshold"],
            "Image-plane speed above which an object is highlighted as moving and an arrow is drawn. This is not a real-world speed.",
        )
        lay.addLayout(grid)
        page.add(card)

        card, lay = _make_card(
            "Motion trails",
            "A trail follows the centre of each tracked box. Shorten the time window for a cleaner stage; raise the point limit for smoother curves.",
        )
        grid = _make_grid()
        self._sliders["trail_points"] = SliderField(
            4, 240, 48, lambda v: f"{v} points", step=4
        )
        r = _add_field(grid, 0, "Trail length", self._sliders["trail_points"])
        self._sliders["trail_seconds"] = SliderField(
            2, 60, 16, lambda v: f"{v / 10:.1f} s", step=1
        )
        r = _add_field(
            grid,
            r,
            "Trail time window",
            self._sliders["trail_seconds"],
            "Points older than this are dropped and the trail fades out over the same window.",
        )
        self._sliders["trail_thickness"] = SliderField(
            1, 6, 2, lambda v: f"{v} px", step=1
        )
        r = _add_field(grid, r, "Trail thickness", self._sliders["trail_thickness"])
        lay.addLayout(grid)
        page.add(card)

        card, lay = _make_card(
            "Directional counting line",
            "Counts objects crossing a virtual line using the track centre with a small hysteresis band. A horizontal line counts down / up; a vertical line counts right / left. Changing the orientation or position resets the crossing counts.",
        )
        grid = _make_grid()
        self._line_enabled = QCheckBox("Show counting line and count crossings")
        self._line_enabled.toggled.connect(self._update_line_controls)
        r = _add_field(grid, 0, "Counting line", self._line_enabled)
        self._line_orientation = QComboBox()
        self._line_orientation.addItem("Horizontal — counts down / up", "horizontal")
        self._line_orientation.addItem("Vertical — counts right / left", "vertical")
        self._line_orientation.currentIndexChanged.connect(self._update_line_controls)
        r = _add_field(grid, r, "Orientation", self._line_orientation)
        self._sliders["line_position"] = SliderField(
            10, 90, 55, lambda v: f"{v}%", step=1
        )
        r = _add_field(
            grid,
            r,
            "Line position",
            self._sliders["line_position"],
            "Position of the line as a percentage of the frame height (horizontal) or width (vertical).",
        )
        lay.addLayout(grid)
        page.add(card)

    def _update_line_controls(self, *_args) -> None:
        enabled = self._line_enabled.isChecked()
        self._line_orientation.setEnabled(enabled)
        self._sliders["line_position"].setEnabled(enabled)

    # -- Camera & source page -------------------------------------------
    def _build_source_page(self, page: _Page) -> None:
        card, lay = _make_card("Input source")
        grid = _make_grid()
        self._source_type = QComboBox()
        self._source_type.addItem("Camera / webcam", "camera")
        self._source_type.addItem("Video file", "video")
        self._source_type.currentIndexChanged.connect(self._update_source_controls)
        self._source_type.currentIndexChanged.connect(self._update_source_info)
        _add_field(grid, 0, "Source type", self._source_type)

        cam_row = QWidget()
        cl = QHBoxLayout(cam_row)
        cl.setContentsMargins(0, 0, 0, 0)
        cl.setSpacing(8)
        self._camera_combo = QComboBox()
        self._camera_combo.currentIndexChanged.connect(self._update_source_info)
        cl.addWidget(self._camera_combo, 1)
        self._refresh_cam_btn = QPushButton("Refresh")
        self._refresh_cam_btn.setProperty("variant", "outline")
        self._refresh_cam_btn.setIcon(theme.icon("reset", theme.TEXT_SOFT, 14))
        self._refresh_cam_btn.setToolTip("Scan for connected cameras again")
        self._refresh_cam_btn.clicked.connect(
            lambda: self._refresh_cameras(select_index=None)
        )
        cl.addWidget(self._refresh_cam_btn)
        r = _add_field(
            grid,
            1,
            "Camera",
            cam_row,
            "Cameras are detected automatically (duplicate metadata nodes are filtered out). Requested resolution is 1280×720 if the camera supports it.",
        )

        vid_row = QWidget()
        vl = QVBoxLayout(vid_row)
        vl.setContentsMargins(0, 0, 0, 0)
        vl.setSpacing(6)
        vr = QHBoxLayout()
        vr.setContentsMargins(0, 0, 0, 0)
        vr.setSpacing(8)
        self._video_edit = QLineEdit()
        self._video_edit.setPlaceholderText("Path to a local video file")
        self._video_edit.editingFinished.connect(self._update_source_info)
        vr.addWidget(self._video_edit, 1)
        browse_vid = QPushButton("Browse…")
        browse_vid.setProperty("variant", "outline")
        browse_vid.setIcon(theme.icon("folder", theme.TEXT_SOFT, 15))
        browse_vid.clicked.connect(self._browse_video)
        vr.addWidget(browse_vid)
        self._video_browse_btn = browse_vid
        vl.addLayout(vr)
        demo_btn = QPushButton("Use bundled demo clip")
        demo_btn.setProperty("variant", "link")
        demo_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        demo_btn.setToolTip(
            "person-bicycle-car-detection.mp4 — 12 fps, 768×432, 54 s, works offline"
        )
        demo_btn.clicked.connect(self._use_demo_clip)
        self._demo_btn = demo_btn
        dl = QHBoxLayout()
        dl.setContentsMargins(0, 0, 0, 0)
        dl.addWidget(demo_btn)
        dl.addStretch(1)
        vl.addLayout(dl)
        r = _add_field(
            grid,
            r,
            "Video file",
            vid_row,
            "MP4, AVI, MOV, MKV or WebM readable by OpenCV. Frames are paced to the file's native frame rate.",
        )

        self._loop_video = QCheckBox("Loop video when it reaches the end")
        r = _add_field(grid, r, "Playback", self._loop_video)
        lay.addLayout(grid)
        page.add(card)

        card, lay = _make_card("Source preview")
        self._source_info = QLabel("")
        self._source_info.setWordWrap(True)
        self._source_info.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        self._source_info.setStyleSheet("color: #B9C6D6; font-size: 9.5pt;")
        lay.addWidget(self._source_info)
        note = make_label(
            "If a camera cannot be opened (missing, busy or disconnected), the app shows a clear message with one-click options to retry or switch to the demo clip. Switching sources while running restarts capture automatically.",
            "hint",
            wrap=True,
        )
        lay.addWidget(note)
        page.add(card)

    def _refresh_cameras(
        self, select_index: int | None = None, quiet: bool = False
    ) -> None:
        try:
            cams = list_cameras()
        except Exception as exc:  # pragma: no cover - hardware dependent
            log.warning("Camera scan failed: %s", exc)
            cams = []
        self._cameras = cams
        if quiet:
            # During construction the combo may not exist yet? It does (built above).
            pass
        combo = getattr(self, "_camera_combo", None)
        if combo is None:
            return
        combo.blockSignals(True)
        combo.clear()
        for cam in cams:
            combo.addItem(f"Camera {cam.index} — {cam.name}", cam.index)
        if not cams:
            combo.addItem("No cameras detected", -1)
        target = select_index
        if target is not None:
            idx = combo.findData(int(target))
            if idx < 0:
                combo.addItem(f"Camera {target} (not detected)", int(target))
                idx = combo.findData(int(target))
            combo.setCurrentIndex(idx)
        combo.blockSignals(False)
        self._update_source_controls()
        if not quiet:
            self._update_source_info()

    def _update_source_controls(self, *_args) -> None:
        if not hasattr(self, "_source_type"):
            return
        is_camera = self._source_type.currentData() == "camera"
        for w in (
            self._camera_combo,
            self._refresh_cam_btn,
        ):
            w.setEnabled(is_camera)
        for w in (
            self._video_edit,
            self._loop_video,
            self._video_browse_btn,
            self._demo_btn,
        ):
            w.setEnabled(not is_camera)

    def _update_source_info(self, *_args) -> None:
        if not hasattr(self, "_source_info"):
            return
        if self._source_type.currentData() == "camera":
            idx = self._camera_combo.currentData()
            name = None
            for cam in self._cameras:
                if cam.index == idx:
                    name = cam.name
                    break
            if idx is None or idx < 0 or not self._cameras:
                self._source_info.setText(
                    "No cameras detected. Connect a webcam, choose “Video file”, or use the bundled demo clip."
                )
                self._source_info.setStyleSheet("color: #FBBF24; font-size: 9.5pt;")
            else:
                self._source_info.setText(
                    f"Camera {idx} — {name or 'unknown device'} · live capture (up to 1280×720 @ 30 fps)."
                )
                self._source_info.setStyleSheet("color: #B9C6D6; font-size: 9.5pt;")
            return
        raw = self._video_edit.text().strip()
        if not raw:
            self._source_info.setText(
                "Enter a video file path or browse for a local clip."
            )
            self._source_info.setStyleSheet("color: #FBBF24; font-size: 9.5pt;")
            return
        cfg = AppConfig()
        cfg.video_path = raw
        path = cfg.video_file()
        if not path.exists():
            self._source_info.setText(f"File not found: {path}")
            self._source_info.setStyleSheet("color: #F87171; font-size: 9.5pt;")
            return
        try:
            info = probe_video(str(path))
        except SourceError as exc:
            self._source_info.setText(f"Cannot read video: {exc}")
            self._source_info.setStyleSheet("color: #F87171; font-size: 9.5pt;")
            return
        except Exception as exc:  # pragma: no cover - defensive
            self._source_info.setText(f"Cannot read video: {exc}")
            self._source_info.setStyleSheet("color: #F87171; font-size: 9.5pt;")
            return
        dur = float(info.get("duration_s") or 0.0)
        dur_txt = f" · {dur:.1f} s" if dur > 0 else ""
        self._source_info.setText(
            f"{info.get('name', path.name)} · {info.get('width')}×{info.get('height')} · "
            f"{float(info.get('fps', 0.0)):.2f} fps{dur_txt}"
        )
        self._source_info.setStyleSheet("color: #B9C6D6; font-size: 9.5pt;")

    def _browse_model(self) -> None:
        start = str(PROJECT_ROOT)
        try:
            cfg = AppConfig()
            cfg.model_path = (
                self._model_edit.text().strip() or self._model_edit.placeholderText()
            )
            if cfg.model_file().exists():
                start = str(cfg.model_file().parent)
        except Exception:
            pass
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select YOLO model weights",
            start,
            "PyTorch weights (*.pt);;All files (*)",
        )
        if not path:
            return
        try:
            p = Path(path).resolve()
            try:
                rel = p.relative_to(PROJECT_ROOT.resolve())
                self._model_edit.setText(rel.as_posix())
            except ValueError:
                self._model_edit.setText(str(p))
        except Exception:
            self._model_edit.setText(path)
        self._on_model_path_changed()

    def _browse_video(self) -> None:
        start = str(PROJECT_ROOT)
        raw = self._video_edit.text().strip()
        if raw:
            cfg = AppConfig()
            cfg.video_path = raw
            p = cfg.video_file()
            if p.parent.exists():
                start = str(p.parent)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Select video file",
            start,
            "Video files (*.mp4 *.avi *.mov *.mkv *.webm *.m4v);;All files (*)",
        )
        if not path:
            return
        try:
            p = Path(path).resolve()
            try:
                rel = p.relative_to(PROJECT_ROOT.resolve())
                self._video_edit.setText(rel.as_posix())
            except ValueError:
                self._video_edit.setText(str(p))
        except Exception:
            self._video_edit.setText(path)
        self._update_source_info()

    def _use_demo_clip(self) -> None:
        self._source_type.setCurrentIndex(self._source_type.findData("video"))
        self._video_edit.setText(SAMPLE_VIDEO_REL)
        self._loop_video.setChecked(True)
        self._update_source_info()

    # -- Display & output page ------------------------------------------
    def _build_display_page(self, page: _Page) -> None:
        card, lay = _make_card(
            "On-frame overlays",
            "Toggles apply immediately and are remembered between sessions. Exhibition mode always enables every overlay for a complete presentation view.",
        )
        grid = QGridLayout()
        grid.setContentsMargins(0, 4, 0, 0)
        grid.setHorizontalSpacing(26)
        grid.setVerticalSpacing(10)
        self._overlay_checks: dict[str, QCheckBox] = {}
        items = [
            (
                "show_boxes",
                "Bounding boxes",
                "Draw detection boxes with corner accents.",
            ),
            ("show_labels", "Class labels", "Show the class name pill above each box."),
            (
                "show_conf",
                "Confidence %",
                "Include the detection confidence in the label.",
            ),
            (
                "show_ids",
                "Tracking IDs",
                "Include the persistent track ID in the label.",
            ),
            (
                "show_trails",
                "Motion trails",
                "Fading trail following each track's centre.",
            ),
            (
                "show_arrows",
                "Motion arrows",
                "Direction arrow for significantly moving objects.",
            ),
            (
                "show_hud",
                "HUD metrics",
                "Resolution, FPS and inference latency chips on the frame.",
            ),
        ]
        for i, (key, label, tip) in enumerate(items):
            cb = QCheckBox(label)
            cb.setToolTip(tip)
            self._overlay_checks[key] = cb
            grid.addWidget(cb, i % 4, i // 4, Qt.AlignmentFlag.AlignLeft)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        lay.addLayout(grid)
        page.add(card)

        card, lay = _make_card("Output folders")
        out_row = QWidget()
        ol = QHBoxLayout(out_row)
        ol.setContentsMargins(0, 0, 0, 0)
        ol.setSpacing(8)
        try:
            dirs = ensure_output_dirs()
            base = dirs["base"]
        except Exception:
            base = PROJECT_ROOT / "outputs"
        self._output_base = base
        path_lbl = QLabel(str(base))
        path_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        path_lbl.setProperty("role", "soft")
        path_lbl.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        ol.addWidget(path_lbl, 1)
        open_btn = QPushButton("Open folder")
        open_btn.setProperty("variant", "outline")
        open_btn.setIcon(theme.icon("folder", theme.TEXT_SOFT, 15))
        open_btn.clicked.connect(self._open_output_folder)
        ol.addWidget(open_btn)
        grid = _make_grid()
        r = _add_field(
            grid,
            0,
            "Outputs folder",
            out_row,
            "snapshots/ — annotated JPEG snapshots   ·   recordings/ — annotated MP4 videos   ·   exports/ — CSV & JSON session data   ·   logs/ — rotating app.log",
        )
        lay.addLayout(grid)
        lay.addWidget(
            make_label(
                "Existing files are never deleted or overwritten by the app; new files get timestamped names.",
                "hint",
                wrap=True,
            )
        )
        page.add(card)

        card, lay = _make_card("Keyboard shortcuts")
        shortcuts = [
            ("Space", "Pause / resume processing"),
            ("S", "Save an annotated snapshot"),
            ("R", "Start / stop recording"),
            ("E", "Toggle Exhibition mode (maximised stage view)"),
            ("F11", "Toggle Exhibition mode"),
            ("Ctrl + R", "Reset session statistics"),
            ("Ctrl + ,", "Open Settings"),
            ("F1 / H", "Help & metric definitions"),
            ("Esc", "Leave Exhibition mode / close dialog"),
        ]
        sg = QGridLayout()
        sg.setContentsMargins(0, 2, 0, 0)
        sg.setHorizontalSpacing(18)
        sg.setVerticalSpacing(7)
        for i, (key, desc) in enumerate(shortcuts):
            k = QLabel(key)
            k.setStyleSheet(
                "background: #0C131C; border: 1px solid #223044; border-radius: 5px; "
                "padding: 2px 8px; color: #E9EFF7; font-weight: 700; font-size: 8.5pt;"
            )
            k.setAlignment(Qt.AlignmentFlag.AlignCenter)
            d = make_label(desc, "soft")
            sg.addWidget(k, i, 0, Qt.AlignmentFlag.AlignLeft)
            sg.addWidget(d, i, 1, Qt.AlignmentFlag.AlignLeft)
        sg.setColumnStretch(1, 1)
        lay.addLayout(sg)
        page.add(card)

    def _open_output_folder(self) -> None:
        try:
            ensure_output_dirs()
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._output_base)))
        except Exception as exc:  # pragma: no cover
            log.warning("Cannot open output folder: %s", exc)

    # -- load / collect -------------------------------------------------
    def _load_widgets(self, cfg: AppConfig) -> None:
        self._model_edit.blockSignals(True)
        self._model_edit.setText(cfg.model_path)
        self._model_edit.blockSignals(False)
        self._sync_model_preset()
        idx = self._device_combo.findData(cfg.device)
        if idx >= 0:
            self._device_combo.setCurrentIndex(idx)
        idx = self._imgsz_combo.findData(int(cfg.imgsz))
        if idx < 0:
            self._imgsz_combo.addItem(imgsz_label(int(cfg.imgsz)), int(cfg.imgsz))
            idx = self._imgsz_combo.findData(int(cfg.imgsz))
        self._imgsz_combo.setCurrentIndex(idx)
        idx = self._fps_combo.findData(float(cfg.target_fps))
        if idx < 0:
            self._fps_combo.addItem(
                f"{float(cfg.target_fps):g} fps cap", float(cfg.target_fps)
            )
            idx = self._fps_combo.findData(float(cfg.target_fps))
        self._fps_combo.setCurrentIndex(idx)
        self._sliders["conf"].setValue(round(cfg.conf * 100))
        self._sliders["iou"].setValue(round(cfg.iou * 100))

        raw_model = cfg.model_path.strip()
        names = read_model_classes(raw_model) if raw_model else None
        catalog = list(names) if names else list(COCO_CLASSES)
        n = len(catalog)
        enabled = {int(c) for c in cfg.enabled_classes}
        states = [i in enabled for i in range(n)]
        if names is None or not any(states):
            # Unreadable model or ids from a different model: use sensible defaults.
            defaults = set(default_classes_for_catalog(catalog))
            states = [i in defaults for i in range(n)]
        self._update_model_info(names)
        self._set_class_catalog(catalog, [i for i, on in enumerate(states) if on])

        self._sliders["track_buffer"].setValue(int(cfg.track_buffer))
        self._sliders["forget_timeout"].setValue(round(cfg.forget_timeout_s * 10))
        self._sliders["motion_threshold"].setValue(round(cfg.motion_threshold))
        self._sliders["trail_points"].setValue(int(cfg.trail_points))
        self._sliders["trail_seconds"].setValue(round(cfg.trail_seconds * 10))
        self._sliders["trail_thickness"].setValue(int(cfg.trail_thickness))
        self._line_enabled.setChecked(bool(cfg.line_enabled))
        idx = self._line_orientation.findData(cfg.line_orientation)
        self._line_orientation.setCurrentIndex(max(0, idx))
        self._sliders["line_position"].setValue(round(cfg.line_position * 100))
        self._update_line_controls()

        idx = self._source_type.findData(cfg.source_type)
        self._source_type.setCurrentIndex(max(0, idx))
        cam_idx = self._camera_combo.findData(int(cfg.camera_index))
        if cam_idx < 0:
            self._camera_combo.addItem(
                f"Camera {cfg.camera_index} (not detected)", int(cfg.camera_index)
            )
            cam_idx = self._camera_combo.findData(int(cfg.camera_index))
        self._camera_combo.setCurrentIndex(cam_idx)
        self._video_edit.setText(cfg.video_path)
        self._loop_video.setChecked(bool(cfg.loop_video))
        for key, cb in self._overlay_checks.items():
            cb.setChecked(bool(getattr(cfg, key)))
        self._update_source_controls()
        self._update_source_info()

    def _restore_defaults(self) -> None:
        defaults = AppConfig()
        # Keep the currently selected source so "Restore defaults" does not
        # silently change what the camera is looking at.
        defaults.source_type = self._source_type.currentData() or defaults.source_type
        defaults.video_path = self._video_edit.text().strip() or defaults.video_path
        cam = self._camera_combo.currentData()
        if isinstance(cam, int) and cam >= 0:
            defaults.camera_index = cam
        self._load_widgets(defaults)
        self._apply_class_filter(self._class_filter.text())
        self._hide_error()
        self._update_class_count()

    def _collect(self) -> tuple[AppConfig | None, str | None, int]:
        """Return (config, error message, page index to focus)."""
        raw = self._model_edit.text().strip()
        if not raw:
            return None, "Model weights path cannot be empty.", 0
        model_path = AppConfig().resolve_path(raw)
        if not model_path.exists():
            return (
                None,
                f"Model weights not found: {model_path}. Keep yolo11n.pt in the project folder or browse to a local .pt weights file.",
                0,
            )
        if not model_path.is_file():
            return None, f"Model path is not a file: {model_path}", 0
        catalog = read_model_classes(raw)
        if catalog is None:
            return (
                None,
                f"Could not read a YOLO detection model from {model_path.name}. Choose a valid .pt weights file.",
                0,
            )
        if catalog == self._class_catalog:
            enabled = [i for i, on in enumerate(self._class_states) if on]
        else:
            # Path changed without leaving the field: use the new model's defaults.
            enabled = default_classes_for_catalog(catalog)
        if not enabled:
            return None, "Select at least one object class to detect.", 1
        src_type = self._source_type.currentData() or "camera"
        vid = self._video_edit.text().strip()
        if src_type == "video" and not vid:
            return None, "Choose a video file or use the bundled demo clip.", 3
        cam_data = self._camera_combo.currentData()
        cam_idx = (
            int(cam_data)
            if isinstance(cam_data, (int, float)) and cam_data >= 0
            else int(self._initial.camera_index)
        )
        data = {
            "source_type": src_type,
            "camera_index": cam_idx,
            "video_path": vid or SAMPLE_VIDEO_REL,
            "loop_video": self._loop_video.isChecked(),
            "target_fps": float(self._fps_combo.currentData()),
            "model_path": raw,
            "device": self._device_combo.currentData() or "auto",
            "imgsz": int(self._imgsz_combo.currentData()),
            "conf": self._sliders["conf"].value() / 100.0,
            "iou": self._sliders["iou"].value() / 100.0,
            "enabled_classes": enabled,
            "track_buffer": self._sliders["track_buffer"].value(),
            "forget_timeout_s": self._sliders["forget_timeout"].value() / 10.0,
            "trail_seconds": self._sliders["trail_seconds"].value() / 10.0,
            "trail_points": self._sliders["trail_points"].value(),
            "trail_thickness": self._sliders["trail_thickness"].value(),
            "motion_threshold": float(self._sliders["motion_threshold"].value()),
            "line_enabled": self._line_enabled.isChecked(),
            "line_orientation": self._line_orientation.currentData() or "horizontal",
            "line_position": self._sliders["line_position"].value() / 100.0,
            "show_boxes": self._overlay_checks["show_boxes"].isChecked(),
            "show_labels": self._overlay_checks["show_labels"].isChecked(),
            "show_conf": self._overlay_checks["show_conf"].isChecked(),
            "show_ids": self._overlay_checks["show_ids"].isChecked(),
            "show_trails": self._overlay_checks["show_trails"].isChecked(),
            "show_arrows": self._overlay_checks["show_arrows"].isChecked(),
            "show_hud": self._overlay_checks["show_hud"].isChecked(),
            "exhibition": self._initial.exhibition,
            "config_version": CONFIG_VERSION,
        }
        try:
            cfg = AppConfig.from_dict(data, strict=True)
        except ValueError as exc:
            return None, str(exc), 0
        # File checks -----------------------------------------------------
        model_path = cfg.model_file()
        if not model_path.exists():
            return (
                None,
                f"Model weights not found: {model_path}. Place yolo11n.pt next to main.py or browse to a local weights file.",
                0,
            )
        if not model_path.is_file():
            return None, f"Model path is not a file: {model_path}", 0
        if cfg.source_type == "video":
            video_path = cfg.video_file()
            if not video_path.exists():
                return (
                    None,
                    f"Video file not found: {video_path}. Browse to a local clip or use the bundled demo clip.",
                    3,
                )
            if not video_path.is_file():
                return None, f"Video path is not a file: {video_path}", 3
        return cfg, None, 0

    # -- validation feedback --------------------------------------------
    def _show_error(self, message: str, page_index: int = 0) -> None:
        self._error_label.setText(message)
        self._error_label.show()
        if 0 <= page_index < len(self._pages):
            self.nav.setCurrentRow(page_index)
            self.stack.setCurrentIndex(page_index)

    def _hide_error(self) -> None:
        self._error_label.hide()

    def _on_apply(self) -> None:
        self._hide_error()
        cfg, error, page_idx = self._collect()
        if cfg is None:
            self._show_error(error or "Invalid settings", page_idx)
            return
        self._result = cfg
        self.accept()

    # Keep focus sane when switching pages.
    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.nav.setFocus()
