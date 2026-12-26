"""Reusable dark-console widgets for VisionTrack AI.

All custom drawing is done with QPainter so the app has no external UI
assets beyond the generated stylesheet images in `theme.py`.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Iterable, Sequence

import numpy as np
from PySide6.QtCore import (
    QEasingCurve,
    QPointF,
    QPropertyAnimation,
    QRectF,
    QSize,
    Qt,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QLinearGradient,
    QPainter,
    QPainterPath,
    QPen,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .theme import (
    ACCENT,
    ACCENT_BRIGHT,
    ACCENT_DEEP,
    BORDER,
    BORDER_SOFT,
    BORDER_STRONG,
    CARD,
    DANGER,
    ELEVATED,
    FAINT,
    INSET,
    MUTED,
    REC,
    SUCCESS,
    TEXT,
    TEXT_SOFT,
    WARN,
)

# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------


def make_label(text: str = "", role: str = "", *, wrap: bool = False) -> QLabel:
    lbl = QLabel(text)
    if role:
        lbl.setProperty("role", role)
    if wrap:
        lbl.setWordWrap(True)
    lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, False)
    return lbl


def hline() -> QFrame:
    line = QFrame()
    line.setProperty("variant", "hdivider")
    line.setFixedHeight(1)
    return line


def vline() -> QFrame:
    line = QFrame()
    line.setProperty("variant", "divider")
    line.setFixedWidth(1)
    line.setFixedHeight(24)
    return line


def card_frame() -> QFrame:
    frame = QFrame()
    frame.setProperty("variant", "card")
    return frame


def bgr_to_qimage(bgr: np.ndarray) -> QImage:
    """Convert a BGR uint8 array to an owning QImage (deep copy)."""
    if bgr is None or not isinstance(bgr, np.ndarray) or bgr.size == 0:
        raise ValueError("Empty frame")
    if bgr.dtype != np.uint8:
        bgr = np.clip(bgr, 0, 255).astype(np.uint8)
    if bgr.ndim == 2:
        arr = np.ascontiguousarray(bgr)
        h, w = arr.shape
        return QImage(
            arr.data, w, h, arr.strides[0], QImage.Format.Format_Grayscale8
        ).copy()
    if bgr.shape[2] == 4:
        rgba = np.ascontiguousarray(bgr[:, :, [2, 1, 0, 3]])
        h, w = rgba.shape[:2]
        return QImage(
            rgba.data, w, h, rgba.strides[0], QImage.Format.Format_RGBA8888
        ).copy()
    if bgr.shape[2] != 3:
        raise ValueError(f"Unsupported frame shape: {bgr.shape}")
    arr = np.ascontiguousarray(bgr)
    h, w = arr.shape[:2]
    image = QImage(arr.data, w, h, arr.strides[0], QImage.Format.Format_BGR888)
    return image.copy()


def format_int(value: float | int) -> str:
    try:
        return f"{int(round(float(value))):,}"
    except (TypeError, ValueError):
        return "0"


def format_elapsed(seconds: float) -> str:
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    if h:
        return f"{h}:{m:02d}:{sec:02d}"
    return f"{m:02d}:{sec:02d}"


# --------------------------------------------------------------------------
# Status chip (top bar)
# --------------------------------------------------------------------------
_DOT = 8


class _Dot(QWidget):
    def __init__(
        self, parent: QWidget | None = None, color: str = MUTED, size: int = 8
    ):
        super().__init__(parent)
        self._color = QColor(color)
        self._size = size
        self.setFixedSize(size, size)

    def set_color(self, color: str) -> None:
        c = QColor(color)
        if c != self._color:
            self._color = c
            self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(self._color)
        s = self._size
        p.drawEllipse(QRectF(0, 0, s, s))
        p.end()


_TONES: dict[str, tuple[str, str, str, str]] = {
    # dot, text, background, border
    "neutral": (MUTED, TEXT_SOFT, CARD, BORDER_SOFT),
    "idle": (FAINT, MUTED, CARD, BORDER_SOFT),
    "starting": (
        WARN,
        "#FDE68A",
        "rgba(251, 191, 36, 0.09)",
        "rgba(251, 191, 36, 0.32)",
    ),
    "live": (
        SUCCESS,
        "#D1FAE5",
        "rgba(52, 211, 153, 0.10)",
        "rgba(52, 211, 153, 0.36)",
    ),
    "paused": (WARN, "#FDE68A", "rgba(251, 191, 36, 0.09)", "rgba(251, 191, 36, 0.32)"),
    "error": (
        DANGER,
        "#FCA5A5",
        "rgba(248, 113, 113, 0.11)",
        "rgba(248, 113, 113, 0.42)",
    ),
    "ended": (WARN, "#FDE68A", "rgba(251, 191, 36, 0.09)", "rgba(251, 191, 36, 0.32)"),
    "accent": (
        ACCENT,
        ACCENT_BRIGHT,
        "rgba(34, 211, 238, 0.09)",
        "rgba(34, 211, 238, 0.34)",
    ),
    "rec": (REC, "#FDA4AF", "rgba(251, 77, 100, 0.13)", "rgba(251, 77, 100, 0.48)"),
}


class StatusChip(QFrame):
    """Small pill with a colored status dot and a label."""

    def __init__(
        self,
        text: str = "",
        tone: str = "neutral",
        parent: QWidget | None = None,
        *,
        min_width: int = 0,
    ):
        super().__init__(parent)
        self.setProperty("variant", "chip")
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(28)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 0, 11, 0)
        lay.setSpacing(6)
        self._dot = _Dot(color=MUTED, size=8)
        lay.addWidget(self._dot, 0, Qt.AlignmentFlag.AlignVCenter)
        self._label = QLabel(text)
        self._label.setProperty("role", "chipText")
        lay.addWidget(self._label, 0, Qt.AlignmentFlag.AlignVCenter)
        if min_width:
            self.setMinimumWidth(min_width)
        self._tone = ""
        self._text = ""
        self._apply(text, tone)

    def set_state(self, text: str, tone: str = "neutral") -> None:
        if text == self._text and tone == self._tone:
            return
        self._apply(text, tone)

    def _apply(self, text: str, tone: str) -> None:
        self._text, self._tone = text, tone
        dot, fg, bg, border = _TONES.get(tone, _TONES["neutral"])
        self._dot.set_color(dot)
        self._label.setText(text)
        self.setStyleSheet(
            f"QFrame {{ background: {bg}; border: 1px solid {border}; border-radius: 14px; }}"
            f"QLabel {{ font-size: 9pt; font-weight: 700; color: {fg}; border: none; background: transparent; }}"
        )


# --------------------------------------------------------------------------
# Video canvas
# --------------------------------------------------------------------------


class VideoCanvas(QWidget):
    """Letterboxed live view with split mode and painted state overlays."""

    MARGIN = 10.0
    PANE_RADIUS = 10.0

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setMinimumSize(420, 260)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._annotated_q: QImage | None = None
        self._raw_q: QImage | None = None
        self._annotated_bgr: np.ndarray | None = None
        self._raw_bgr: np.ndarray | None = None
        self._seq: int = -1
        self._split: bool = False

        self._overlay_state: str = "idle"
        self._overlay_title: str = "Ready when you are"
        self._overlay_message: str = ""
        self._overlay_hint: str = ""
        self._overlay_icon: str = "reticle"
        self._actions: list[tuple[str, Callable[[], None], str]] = []
        self._action_rects: list[QRectF] = []
        self._hover_action: int = -1

        self._spin_phase = 0.0
        self._spin_timer = QTimer(self)
        self._spin_timer.setInterval(40)
        self._spin_timer.timeout.connect(self._tick_spin)

    # -- data -----------------------------------------------------------
    def set_frames(
        self, annotated_bgr: np.ndarray | None, raw_bgr: np.ndarray | None, seq: int
    ) -> None:
        if seq == self._seq and (
            annotated_bgr is None or self._annotated_q is not None
        ):
            return
        self._seq = seq
        self._annotated_bgr = (
            annotated_bgr if isinstance(annotated_bgr, np.ndarray) else None
        )
        self._raw_bgr = raw_bgr if isinstance(raw_bgr, np.ndarray) else None
        self._annotated_q = None
        self._raw_q = None
        try:
            if self._annotated_bgr is not None:
                self._annotated_q = bgr_to_qimage(self._annotated_bgr)
            if self._split and self._raw_bgr is not None:
                self._raw_q = bgr_to_qimage(self._raw_bgr)
        except Exception:
            self._annotated_q = None
            self._raw_q = None
        self._overlay_rects_dirty()
        self.update()

    def clear_frames(self) -> None:
        self._annotated_q = None
        self._raw_q = None
        self._annotated_bgr = None
        self._raw_bgr = None
        self._seq = -1
        self._action_rects = []
        self.update()

    def has_frames(self) -> bool:
        return self._annotated_q is not None

    def set_split(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled == self._split:
            return
        self._split = enabled
        if enabled and self._raw_bgr is not None and self._raw_q is None:
            try:
                self._raw_q = bgr_to_qimage(self._raw_bgr)
            except Exception:
                self._raw_q = None
        self.update()

    @property
    def split(self) -> bool:
        return self._split

    # -- overlay --------------------------------------------------------
    def set_overlay(
        self,
        state: str,
        title: str = "",
        message: str = "",
        actions: Sequence[tuple[str, Callable[[], None], str]] | None = None,
        *,
        hint: str = "",
    ) -> None:
        self._overlay_state = state
        self._overlay_title = title
        self._overlay_message = message
        self._overlay_hint = hint
        self._actions = list(actions or [])
        self._overlay_icon = {
            "idle": "reticle",
            "starting": "spinner",
            "error": "warning",
            "ended": "video",
            "paused": "pause",
            "running": "reticle",
        }.get(state, "info")
        self._hover_action = -1
        self._action_rects = []
        if state == "starting":
            if not self._spin_timer.isActive():
                self._spin_timer.start()
        else:
            self._spin_timer.stop()
        self.setCursor(Qt.CursorShape.ArrowCursor)
        self.update()

    def _tick_spin(self) -> None:
        if self._overlay_state == "starting":
            self._spin_phase = (self._spin_phase + 0.11) % (2 * math.pi)
            self.update()
        else:
            self._spin_timer.stop()

    def _overlay_rects_dirty(self) -> None:
        self._action_rects = []

    def _overlay_active(self) -> bool:
        if self._overlay_state in ("idle", "error", "ended", "starting"):
            return True
        if self._overlay_state == "paused":
            return self.has_frames()
        return False

    # -- geometry -------------------------------------------------------
    def _outer_rect(self) -> QRectF:
        return QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)

    def _content_rect(self) -> QRectF:
        r = QRectF(self.rect())
        m = self.MARGIN
        return r.adjusted(m, m, -m, -m)

    def _pane_rects(self) -> tuple[QRectF, QRectF | None]:
        r = self._content_rect()
        if not self._split:
            return r, None
        gap = 8.0
        half = (r.width() - gap) / 2.0
        left = QRectF(r.x(), r.y(), half, r.height())
        right = QRectF(r.x() + half + gap, r.y(), half, r.height())
        return left, right

    @staticmethod
    def _fit_rect(image_w: int, image_h: int, box: QRectF) -> QRectF:
        if image_w <= 0 or image_h <= 0 or box.width() <= 0 or box.height() <= 0:
            return box
        scale = min(box.width() / image_w, box.height() / image_h)
        w = image_w * scale
        h = image_h * scale
        x = box.x() + (box.width() - w) / 2.0
        y = box.y() + (box.height() - h) / 2.0
        return QRectF(x, y, w, h)

    # -- painting -------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        outer = QRectF(self.rect())
        bg_path = QPainterPath()
        bg_path.addRoundedRect(outer, 14, 14)
        p.fillPath(bg_path, QColor("#05080C"))
        p.setClipPath(bg_path)

        # Subtle dot grid for empty areas (cheap, deterministic).
        self._paint_backdrop(p, outer)

        left_box, right_box = self._pane_rects()
        self._action_rects = []

        if self._annotated_q is not None and right_box is not None:
            self._paint_pane(p, self._raw_q, left_box, caption="LIVE INPUT", tag="RAW")
            self._paint_pane(
                p,
                self._annotated_q,
                right_box,
                caption="ANNOTATED · TRACKING",
                tag="AI",
            )
        elif self._annotated_q is not None:
            self._paint_pane(p, self._annotated_q, left_box, caption=None)

        if self._overlay_active():
            self._paint_overlay(p, outer)
        elif self._overlay_state == "paused":
            pass

        # Hairline border on top.
        pen = QPen(QColor(BORDER_SOFT), 1.0)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(outer.adjusted(0.5, 0.5, -0.5, -0.5), 14, 14)
        p.end()

    def _paint_backdrop(self, p: QPainter, outer: QRectF) -> None:
        if self._annotated_q is not None:
            return
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#0A1018"))
        p.drawRect(outer)
        # sparse dot lattice
        p.setBrush(QColor(255, 255, 255, 12))
        step = 28
        y = 16
        while y < outer.height():
            x = 16
            while x < outer.width():
                p.drawEllipse(QPointF(x, y), 1.1, 1.1)
                x += step
            y += step
        # faint vignette band
        grad = QLinearGradient(0, 0, 0, outer.height())
        grad.setColorAt(0.0, QColor(34, 211, 238, 10))
        grad.setColorAt(0.45, QColor(0, 0, 0, 0))
        grad.setColorAt(1.0, QColor(0, 0, 0, 70))
        p.fillRect(outer, grad)

    def _paint_pane(
        self,
        p: QPainter,
        image: QImage | None,
        box: QRectF,
        *,
        caption: str | None,
        tag: str = "",
    ) -> None:
        if image is None or image.isNull():
            # placeholder pane (split mode before raw frame arrives)
            path = QPainterPath()
            path.addRoundedRect(box, self.PANE_RADIUS, self.PANE_RADIUS)
            p.save()
            p.setClipPath(path)
            p.fillPath(path, QColor("#070B11"))
            p.restore()
            p.setPen(QPen(QColor(BORDER_SOFT), 1.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRoundedRect(
                box.adjusted(0.5, 0.5, -0.5, -0.5), self.PANE_RADIUS, self.PANE_RADIUS
            )
            return
        # Captions live in a slim header row above each pane so they never
        # cover on-frame HUD pills, model labels or track boxes.
        caption_h = 30.0 if caption else 0.0
        image_box = QRectF(
            box.x(),
            box.y() + caption_h,
            box.width(),
            max(1.0, box.height() - caption_h),
        )
        target = self._fit_rect(image.width(), image.height(), image_box)
        path = QPainterPath()
        path.addRoundedRect(target, self.PANE_RADIUS, self.PANE_RADIUS)
        p.save()
        p.setClipPath(path)
        # pane background (black bars)
        p.fillPath(path, QColor("#04070B"))
        p.drawImage(target, image)
        p.restore()

        p.setPen(QPen(QColor(255, 255, 255, 22), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawRoundedRect(
            target.adjusted(0.5, 0.5, -0.5, -0.5), self.PANE_RADIUS, self.PANE_RADIUS
        )

        if caption:
            self._paint_pane_caption(p, box, caption, tag)

    def _paint_pane_caption(
        self, p: QPainter, box: QRectF, caption: str, tag: str
    ) -> None:
        font = theme.ui_font(8.5, QFont.Weight.Bold)
        font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 0.8)
        fm = QFontMetricsF(font)
        tag_w = 0.0
        if tag:
            tag_w = fm.horizontalAdvance(tag) + 16
        text_w = fm.horizontalAdvance(caption)
        w = 12 + tag_w + (6 if tag else 0) + text_w + 12
        h = 24.0
        x = box.x() + 4.0
        y = box.y() + 1.0
        rect = QRectF(x, y, min(w, box.width() - 8.0), h)
        path = QPainterPath()
        path.addRoundedRect(rect, 8, 8)
        p.fillPath(path, QColor(6, 10, 16, 205))
        p.setPen(QPen(QColor(255, 255, 255, 28), 1.0))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(path)
        cx = x + 10
        if tag:
            tag_rect = QRectF(cx, y + 4.5, tag_w - 2, h - 9.0)
            tp = QPainterPath()
            tp.addRoundedRect(tag_rect, 4, 4)
            p.fillPath(tp, QColor(34, 211, 238, 40))
            p.setFont(theme.ui_font(7.5, QFont.Weight.Bold))
            p.setPen(QColor(ACCENT_BRIGHT))
            p.drawText(tag_rect, int(Qt.AlignmentFlag.AlignCenter), tag)
            cx += tag_w + 4
        p.setFont(font)
        p.setPen(QColor(TEXT_SOFT))
        p.drawText(
            QRectF(cx, y, rect.right() - cx - 8, h),
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
            caption,
        )

    def _paint_overlay(self, p: QPainter, outer: QRectF) -> None:
        state = self._overlay_state
        has_frame = self._annotated_q is not None
        p.save()
        p.setClipRect(outer)
        if state == "paused":
            p.fillRect(outer, QColor(4, 8, 13, 120))
            self._paint_paused_badge(p, outer)
            p.restore()
            return

        # Dim everything behind the message card.
        if has_frame:
            p.fillRect(outer, QColor(4, 8, 13, 185))
        else:
            grad = QLinearGradient(
                outer.center().x(), 0, outer.center().x(), outer.height()
            )
            grad.setColorAt(0.0, QColor(8, 13, 20, 40))
            grad.setColorAt(0.55, QColor(6, 10, 16, 30))
            grad.setColorAt(1.0, QColor(4, 7, 11, 90))
            p.fillRect(outer, grad)

        cx = outer.center().x()
        cy = outer.center().y() - 12.0
        card_w = min(560.0, max(340.0, outer.width() - 80.0))

        # Measure the text block first so the icon sits above it.
        title_font = theme.ui_font(17.0, QFont.Weight.Bold)
        title_fm = QFontMetricsF(title_font)
        msg_font = theme.ui_font(10.5, QFont.Weight.Normal)
        msg_fm = QFontMetricsF(msg_font)
        hint_font = theme.ui_font(9.0, QFont.Weight.Normal)
        hint_fm = QFontMetricsF(hint_font)

        text_w = card_w - 40.0
        title_lines = self._wrap_lines(
            self._overlay_title, title_fm, text_w, max_lines=2
        )
        msg_lines = (
            self._wrap_lines(self._overlay_message, msg_fm, text_w, max_lines=4)
            if self._overlay_message
            else []
        )
        title_lh = title_fm.lineSpacing() * 1.06
        msg_lh = msg_fm.lineSpacing() * 1.12
        title_h = len(title_lines) * title_lh
        msg_h = len(msg_lines) * msg_lh

        icon_box = 64.0
        gap_icon = 18.0
        gap_msg = 8.0 if msg_lines else 0.0
        gap_btns = 20.0 if self._actions else 0.0
        btn_h = 38.0
        hint_h = (hint_fm.height() + 14.0) if self._overlay_hint else 0.0
        actions_h = btn_h if self._actions else 0.0

        total_h = (
            icon_box
            + gap_icon
            + title_h
            + gap_msg
            + msg_h
            + gap_btns
            + actions_h
            + hint_h
        )
        top = cy - total_h / 2.0
        top = max(outer.top() + 22.0, min(top, outer.bottom() - total_h - 18.0))

        # Soft dark card behind content when the canvas is large.
        if outer.width() >= 640 and outer.height() >= 420:
            pad_x, pad_y = 34.0, 26.0
            card = QRectF(cx - card_w / 2.0, top - pad_y, card_w, total_h + 2 * pad_y)
            cpath = QPainterPath()
            cpath.addRoundedRect(card, 18, 18)
            p.fillPath(cpath, QColor(9, 14, 21, 150))
            p.setPen(QPen(QColor(255, 255, 255, 20), 1.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPath(cpath)

        # Icon tile
        y = top
        icon_rect = QRectF(cx - icon_box / 2.0, y, icon_box, icon_box)
        self._paint_overlay_icon(p, state, icon_rect)
        y += icon_box + gap_icon

        # Title
        p.setFont(title_font)
        p.setPen(QColor("#F3F8FD"))
        for line in title_lines:
            p.drawText(
                QRectF(cx - text_w / 2.0, y, text_w, title_lh),
                int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop),
                line,
            )
            y += title_lh

        # Message
        if msg_lines:
            y += gap_msg
            p.setFont(msg_font)
            p.setPen(QColor(MUTED if state == "idle" else TEXT_SOFT))
            for line in msg_lines:
                p.drawText(
                    QRectF(cx - text_w / 2.0, y, text_w, msg_lh),
                    int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop),
                    line,
                )
                y += msg_lh

        # Action buttons (painted, hit-tested)
        if self._actions:
            y += gap_btns
            self._paint_actions(p, cx, y, btn_h)
            y += btn_h

        if self._overlay_hint:
            y += 8.0
            p.setFont(hint_font)
            p.setPen(QColor(FAINT))
            hint_w = hint_fm.horizontalAdvance(self._overlay_hint)
            p.drawText(
                QRectF(cx - hint_w / 2.0, y, hint_w + 2, hint_fm.height() + 4),
                int(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop),
                self._overlay_hint,
            )
        p.restore()

    def _paint_paused_badge(self, p: QPainter, outer: QRectF) -> None:
        font = theme.ui_font(10.0, QFont.Weight.Bold)
        fm = QFontMetricsF(font)
        text = "PAUSED  ·  press Space to resume"
        w = fm.horizontalAdvance(text) + 46
        h = 36.0
        rect = QRectF(outer.center().x() - w / 2.0, outer.top() + 22.0, w, h)
        path = QPainterPath()
        path.addRoundedRect(rect, 18, 18)
        p.fillPath(path, QColor(12, 18, 27, 225))
        p.setPen(QPen(QColor(251, 191, 36, 130), 1.0))
        p.drawPath(path)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(WARN))
        p.drawRoundedRect(QRectF(rect.x() + 16, rect.y() + 11, 3.4, 14), 1.2, 1.2)
        p.drawRoundedRect(QRectF(rect.x() + 22, rect.y() + 11, 3.4, 14), 1.2, 1.2)
        p.setFont(font)
        p.setPen(QColor("#FDE68A"))
        p.drawText(
            QRectF(rect.x() + 34, rect.y(), rect.width() - 44, rect.height()),
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
            text,
        )

    def _paint_overlay_icon(self, p: QPainter, state: str, rect: QRectF) -> None:
        path = QPainterPath()
        path.addRoundedRect(rect, 18, 18)
        if state == "error":
            fill, border, col = (
                QColor(248, 113, 113, 22),
                QColor(248, 113, 113, 90),
                QColor(DANGER),
            )
        elif state in ("ended", "paused"):
            fill, border, col = (
                QColor(251, 191, 36, 18),
                QColor(251, 191, 36, 80),
                QColor(WARN),
            )
        else:
            fill, border, col = (
                QColor(34, 211, 238, 18),
                QColor(34, 211, 238, 80),
                QColor(ACCENT),
            )
        p.fillPath(path, fill)
        p.setPen(QPen(border, 1.2))
        p.drawPath(path)

        c = rect.center()
        s = 30.0
        inner = QRectF(c.x() - s / 2.0, c.y() - s / 2.0, s, s)
        if state == "starting":
            pen = QPen(QColor(255, 255, 255, 40), 2.6)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(inner.adjusted(3, 3, -3, -3))
            pen = QPen(col, 2.8)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawArc(
                inner.adjusted(3, 3, -3, -3),
                int((-self._spin_phase * 180 / math.pi) * 16),
                int(100 * 16),
            )
        elif state == "idle":
            icon = theme.icon("reticle", ACCENT, 30, ACCENT)
            icon.paint(p, inner.toRect(), Qt.AlignmentFlag.AlignCenter)
        elif state == "error":
            icon = theme.icon("warning", DANGER, 30, DANGER)
            icon.paint(p, inner.toRect(), Qt.AlignmentFlag.AlignCenter)
        elif state == "ended":
            icon = theme.icon("video", WARN, 30, WARN)
            icon.paint(p, inner.toRect(), Qt.AlignmentFlag.AlignCenter)
        else:
            icon = theme.icon("info", ACCENT, 30, ACCENT)
            icon.paint(p, inner.toRect(), Qt.AlignmentFlag.AlignCenter)

    def _paint_actions(self, p: QPainter, cx: float, y: float, height: float) -> None:
        font = theme.ui_font(10.5, QFont.Weight.Bold)
        fm = QFontMetricsF(font)
        pad_x = 22.0
        gap = 10.0
        widths = [
            fm.horizontalAdvance(label) + pad_x * 2 for label, _, _ in self._actions
        ]
        total = sum(widths) + gap * (len(widths) - 1)
        x = cx - total / 2.0
        self._action_rects = []
        for index, ((label, _cb, variant), w) in enumerate(zip(self._actions, widths)):
            rect = QRectF(x, y, w, height)
            self._action_rects.append(rect)
            is_hover = index == self._hover_action
            path = QPainterPath()
            path.addRoundedRect(rect, 9, 9)
            if variant == "primary":
                bg = QColor(ACCENT_BRIGHT if is_hover else ACCENT)
                p.fillPath(path, bg)
                p.setPen(QColor("#04151C"))
            elif variant == "danger":
                bg = QColor(248, 113, 113, 60 if is_hover else 32)
                p.fillPath(path, bg)
                p.setPen(QPen(QColor(DANGER), 1.2))
                p.drawPath(path)
                p.setPen(QColor("#FEE2E2"))
            else:
                p.fillPath(path, QColor(255, 255, 255, 16 if is_hover else 8))
                p.setPen(QPen(QColor(255, 255, 255, 60 if is_hover else 32), 1.0))
                p.drawPath(path)
                p.setPen(QColor("#E9EFF7"))
            p.setFont(font)
            p.drawText(rect, int(Qt.AlignmentFlag.AlignCenter), label)
            x += w + gap

    @staticmethod
    def _wrap_lines(
        text: str, fm: QFontMetricsF, width: float, max_lines: int = 4
    ) -> list[str]:
        if not text:
            return []
        lines: list[str] = []
        for paragraph in str(text).split("\n"):
            words = paragraph.split()
            if not words:
                lines.append("")
                continue
            current = words[0]
            for word in words[1:]:
                trial = current + " " + word
                if fm.horizontalAdvance(trial) <= width:
                    current = trial
                else:
                    lines.append(current)
                    current = word
            lines.append(current)
        if len(lines) > max_lines:
            lines = lines[:max_lines]
            lines[-1] = fm.elidedText(
                lines[-1] + " …", Qt.TextElideMode.ElideRight, width
            )
        return lines

    # -- interaction ----------------------------------------------------
    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        pos = QPointF(event.position())
        hover = -1
        for i, rect in enumerate(self._action_rects):
            if rect.contains(pos):
                hover = i
                break
        if hover != self._hover_action:
            self._hover_action = hover
            self.setCursor(
                Qt.CursorShape.PointingHandCursor
                if hover >= 0
                else Qt.CursorShape.ArrowCursor
            )
            self.update()
        super().mouseMoveEvent(event)

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            pos = QPointF(event.position())
            for i, rect in enumerate(self._action_rects):
                if rect.contains(pos) and i < len(self._actions):
                    callback = self._actions[i][1]
                    self.setFocus()
                    if callable(callback):
                        callback()
                    event.accept()
                    return
        super().mousePressEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802
        if self._hover_action != -1:
            self._hover_action = -1
            self.setCursor(Qt.CursorShape.ArrowCursor)
            self.update()
        super().leaveEvent(event)

    def sizeHint(self) -> QSize:
        return QSize(960, 560)


# --------------------------------------------------------------------------
# Stat tile
# --------------------------------------------------------------------------
_TILE_TONE_COLORS = {
    "default": "#F4F8FC",
    "accent": ACCENT,
    "success": SUCCESS,
    "warn": WARN,
    "danger": DANGER,
    "record": "#FDA4AF",
}


class StatTile(QFrame):
    def __init__(
        self, title: str, value: str = "0", sub: str = "", parent: QWidget | None = None
    ):
        super().__init__(parent)
        self.setProperty("variant", "card")
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(13, 10, 12, 10)
        lay.setSpacing(1)
        self._title = QLabel(title.upper())
        self._title.setProperty("role", "tileTitle")
        self._value = QLabel(value)
        self._value.setProperty("role", "tileValue")
        self._sub = QLabel(sub)
        self._sub.setProperty("role", "tileSub")
        self._sub.setMinimumHeight(15)
        lay.addWidget(self._title)
        lay.addWidget(self._value)
        lay.addWidget(self._sub)
        self._tone = "default"

    def set_values(
        self, value: str, sub: str | None = None, tone: str = "default"
    ) -> None:
        if self._value.text() != value:
            self._value.setText(value)
        if sub is not None and self._sub.text() != sub:
            self._sub.setText(sub)
        if tone != self._tone:
            self._tone = tone
            color = _TILE_TONE_COLORS.get(tone, _TILE_TONE_COLORS["default"])
            self._value.setStyleSheet(f"color: {color};")


# --------------------------------------------------------------------------
# Class distribution bars
# --------------------------------------------------------------------------
_BAR_COLORS = [ACCENT, "#A78BFA", "#34D399", "#FBBF24", "#38BDF8", "#FB7185"]


class ClassBarChart(QWidget):
    MAX_ROWS = 6

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._rows: list[tuple[str, int]] = []
        self.setMinimumHeight(118)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum)

    def set_data(self, class_counts: dict[str, int] | None) -> None:
        if not class_counts:
            rows: list[tuple[str, int]] = []
        else:
            rows = sorted(
                ((str(k), int(v)) for k, v in class_counts.items() if int(v) > 0),
                key=lambda kv: (-kv[1], kv[0]),
            )[: self.MAX_ROWS]
        if rows == self._rows:
            return
        self._rows = rows
        rows_n = max(3, len(rows))
        self.setMinimumHeight(rows_n * 27 + 10)
        self.updateGeometry()
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        w, h = float(self.width()), float(self.height())
        if not self._rows:
            p.setFont(theme.ui_font(9.5))
            p.setPen(QColor(FAINT))
            p.drawText(
                QRectF(2, 0, w - 4, h),
                int(Qt.AlignmentFlag.AlignCenter),
                "No objects in view",
            )
            p.end()
            return

        name_font = theme.ui_font(9.5, QFont.Weight.Medium)
        name_fm = QFontMetricsF(name_font)
        value_font = theme.ui_font(9.0, QFont.Weight.Bold)
        value_fm = QFontMetricsF(value_font)
        label_w = min(108.0, max(78.0, w * 0.34))
        value_w = 38.0
        bar_x = label_w + 10.0
        bar_max = max(24.0, w - bar_x - value_w - 4.0)
        row_h = 27.0
        max_val = max(v for _, v in self._rows)
        top = 3.0
        for i, (name, count) in enumerate(self._rows):
            cy = top + row_h * (i + 0.5)
            # name
            p.setFont(name_font)
            p.setPen(QColor(TEXT_SOFT))
            elided = name_fm.elidedText(name, Qt.TextElideMode.ElideRight, label_w)
            p.drawText(
                QRectF(2, cy - row_h / 2.0, label_w, row_h),
                int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                elided,
            )
            # track
            bar_h = 8.0
            track = QRectF(bar_x, cy - bar_h / 2.0, bar_max, bar_h)
            tp = QPainterPath()
            tp.addRoundedRect(track, bar_h / 2.0, bar_h / 2.0)
            p.fillPath(tp, QColor("#1A2635"))
            # fill
            frac = count / max_val if max_val > 0 else 0.0
            fill_w = max(bar_h, bar_max * frac)
            color = QColor(_BAR_COLORS[i % len(_BAR_COLORS)])
            fill_rect = QRectF(track.x(), track.y(), fill_w, bar_h)
            fp = QPainterPath()
            fp.addRoundedRect(fill_rect, bar_h / 2.0, bar_h / 2.0)
            color.setAlpha(230)
            p.fillPath(fp, color)
            # value
            p.setFont(value_font)
            p.setPen(QColor(TEXT))
            p.drawText(
                QRectF(w - value_w - 2, cy - row_h / 2.0, value_w, row_h),
                int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight),
                str(count),
            )
        p.end()


# --------------------------------------------------------------------------
# Sparkline (objects visible over time)
# --------------------------------------------------------------------------


class SparklineChart(QWidget):
    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._points: list[tuple[float, float]] = []
        self.setMinimumHeight(116)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(116)

    def set_data(self, history: Iterable[Sequence[float]] | None) -> None:
        pts: list[tuple[float, float]] = []
        for row in history or ():
            try:
                pts.append((float(row[0]), float(row[1])))
            except (TypeError, ValueError, IndexError):
                continue
        if pts == self._points:
            return
        self._points = pts
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        w, h = float(self.width()), float(self.height())
        left, right, top, bottom = 4.0, 4.0, 10.0, 20.0
        plot_w = max(10.0, w - left - right)
        plot_h = max(10.0, h - top - bottom)

        small = theme.ui_font(8.0, QFont.Weight.Medium)
        fm = QFontMetricsF(small)

        if len(self._points) < 2:
            p.setFont(theme.ui_font(9.5))
            p.setPen(QColor(FAINT))
            p.drawText(
                QRectF(0, 0, w, h),
                int(Qt.AlignmentFlag.AlignCenter),
                "Collecting samples…",
            )
            p.end()
            return

        t0 = self._points[0][0]
        t1 = self._points[-1][0]
        span = max(0.1, t1 - t0)
        max_v = max(v for _, v in self._points)
        y_max = max(2.0, math.ceil(max_v * 1.25))

        def mx(t: float) -> float:
            return left + (t - t0) / span * plot_w

        def my(v: float) -> float:
            return top + plot_h - (v / y_max) * plot_h

        # grid lines
        grid_pen = QPen(QColor(255, 255, 255, 16), 1.0)
        grid_pen.setStyle(Qt.PenStyle.DashLine)
        p.setPen(grid_pen)
        for gv in (0.5, 1.0):
            gy = my(y_max * gv)
            p.drawLine(QPointF(left, gy), QPointF(w - right, gy))
        p.setPen(QPen(QColor(255, 255, 255, 26), 1.0))
        p.drawLine(QPointF(left, top + plot_h), QPointF(w - right, top + plot_h))

        # area fill
        line_path = QPainterPath()
        line_path.moveTo(mx(self._points[0][0]), my(self._points[0][1]))
        for t, v in self._points[1:]:
            line_path.lineTo(mx(t), my(min(v, y_max)))

        area = QPainterPath(line_path)
        area.lineTo(mx(t1), top + plot_h)
        area.lineTo(mx(t0), top + plot_h)
        area.closeSubpath()
        grad = QLinearGradient(0, top, 0, top + plot_h)
        grad.setColorAt(0.0, QColor(34, 211, 238, 82))
        grad.setColorAt(1.0, QColor(34, 211, 238, 2))
        p.fillPath(area, grad)

        pen = QPen(QColor(ACCENT), 2.0)
        pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        p.setPen(pen)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(line_path)

        # last point
        lx, ly = mx(self._points[-1][0]), my(min(self._points[-1][1], y_max))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(34, 211, 238, 60))
        p.drawEllipse(QPointF(lx, ly), 6.0, 6.0)
        p.setBrush(QColor(ACCENT_BRIGHT))
        p.drawEllipse(QPointF(lx, ly), 3.0, 3.0)

        # labels
        p.setFont(small)
        p.setPen(QColor(FAINT))
        p.drawText(
            QRectF(left, h - bottom + 3, 90, bottom - 2),
            int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
            f"last {span:.0f} s",
        )
        peak_txt = f"peak {int(max_v)}"
        pw = fm.horizontalAdvance(peak_txt)
        p.drawText(
            QRectF(w - right - pw - 4, 0, pw + 4, top + 2),
            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            peak_txt,
        )
        now_txt = "now"
        nw = fm.horizontalAdvance(now_txt)
        p.drawText(
            QRectF(w - right - nw - 2, h - bottom + 3, nw + 2, bottom - 2),
            int(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter),
            now_txt,
        )
        p.end()


# --------------------------------------------------------------------------
# Event log
# --------------------------------------------------------------------------
_EVENT_COLORS = {
    "track": ACCENT,
    "cross": WARN,
    "system": MUTED,
    "warn": WARN,
    "error": DANGER,
    "info": ACCENT,
}


class EventLogView(QWidget):
    MAX_ROWS = 7
    ROW_H = 25.0

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self._events: list[dict] = []
        self._seq = -1
        self.setFixedHeight(int(self.MAX_ROWS * self.ROW_H + 2))
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

    def set_events(self, events: list[dict] | None, seq: int | None = None) -> None:
        if seq is not None and seq == self._seq:
            return
        self._seq = seq if seq is not None else -1
        self._events = list(events or [])
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
        w, h = float(self.width()), float(self.height())
        if not self._events:
            p.setFont(theme.ui_font(9.5))
            p.setPen(QColor(FAINT))
            p.drawText(
                QRectF(2, 0, w - 4, min(h, 60.0)),
                int(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter),
                "Activity will appear here once tracking starts.",
            )
            p.end()
            return

        msg_font = theme.ui_font(9.2, QFont.Weight.Normal)
        msg_fm = QFontMetricsF(msg_font)
        clock_font = theme.ui_font(8.2, QFont.Weight.Medium)
        rows = self._events[: self.MAX_ROWS]
        for i, ev in enumerate(rows):
            y = i * self.ROW_H
            kind = str(ev.get("kind", "system"))
            color = QColor(_EVENT_COLORS.get(kind, MUTED))
            # bullet
            p.setPen(Qt.PenStyle.NoPen)
            c = QColor(color)
            c.setAlpha(55 if i > 0 else 90)
            p.setBrush(c)
            p.drawEllipse(QPointF(7.0, y + self.ROW_H / 2.0), 6.5, 6.5)
            c2 = QColor(color)
            c2.setAlpha(255 if i == 0 else 200)
            p.setBrush(c2)
            p.drawEllipse(QPointF(7.0, y + self.ROW_H / 2.0), 2.6, 2.6)

            clock = str(ev.get("clock", ""))
            p.setFont(clock_font)
            p.setPen(QColor(FAINT))
            cw = 46.0
            p.drawText(
                QRectF(w - cw - 2, y, cw, self.ROW_H),
                int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight),
                clock,
            )
            msg = str(ev.get("message", ""))
            avail = max(20.0, w - 20.0 - cw - 8.0)
            p.setFont(msg_font)
            p.setPen(QColor(TEXT if i == 0 else TEXT_SOFT))
            p.drawText(
                QRectF(20.0, y, avail, self.ROW_H),
                int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                msg_fm.elidedText(msg, Qt.TextElideMode.ElideRight, avail),
            )
        p.end()


# --------------------------------------------------------------------------
# Directional crossing card
# --------------------------------------------------------------------------


class CrossingCard(QFrame):
    """Live directional line-crossing counts, grouped by direction."""

    def __init__(self, parent: QWidget | None = None):
        super().__init__(parent)
        self.setProperty("variant", "card")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 13)
        lay.setSpacing(8)

        head = QHBoxLayout()
        head.setSpacing(6)
        title = make_label("Directional Line Crossing", "cardTitle")
        head.addWidget(title)
        head.addStretch(1)
        self._geom = make_label("Horizontal · 55%", "cardSub")
        head.addWidget(self._geom)
        lay.addLayout(head)

        counts = QHBoxLayout()
        counts.setSpacing(8)
        self._tile_a = self._make_count_tile()
        self._tile_b = self._make_count_tile()
        counts.addWidget(self._tile_a["frame"])
        counts.addWidget(self._tile_b["frame"])
        lay.addLayout(counts)

        self._total = make_label("Total crossings · 0", "cardSub")
        lay.addWidget(self._total)
        self._hint = make_label(
            "Counting line is off — enable it in Settings › Tracking & Motion.",
            "hint",
            wrap=True,
        )
        self._hint.hide()
        lay.addWidget(self._hint)
        self._last_state: tuple | None = None

    @staticmethod
    def _make_count_tile() -> dict:
        frame = QFrame()
        frame.setProperty("variant", "inset")
        v = QVBoxLayout(frame)
        v.setContentsMargins(10, 8, 10, 8)
        v.setSpacing(1)
        cap = make_label("—", "tileTitle")
        val = QLabel("0")
        val.setStyleSheet("font-size: 17pt; font-weight: 800; color: #F4F8FC;")
        v.addWidget(cap)
        v.addWidget(val)
        return {"frame": frame, "cap": cap, "val": val}

    def update_from(self, crossing: dict | None, *, enabled: bool = True) -> None:
        c = crossing or {}
        orientation = c.get("orientation", "horizontal")
        position = float(c.get("position", 0.55))
        counts = {
            "up": int(c.get("up", 0)),
            "down": int(c.get("down", 0)),
            "left": int(c.get("left", 0)),
            "right": int(c.get("right", 0)),
        }
        total = int(c.get("total", sum(counts.values())))
        active = enabled and bool(c.get("enabled", True))
        if orientation == "vertical":
            label_a, key_a, label_b, key_b = "RIGHT →", "right", "LEFT ←", "left"
        else:
            label_a, key_a, label_b, key_b = "DOWN ↓", "down", "UP ↑", "up"
        state = (
            label_a,
            key_a,
            label_b,
            key_b,
            counts[key_a],
            counts[key_b],
            total,
            active,
            orientation,
            round(position, 3),
        )
        if state == self._last_state:
            return
        self._last_state = state
        self._tile_a["cap"].setText(label_a)
        self._tile_a["val"].setText(f"{counts[key_a]:,}" if active else "—")
        self._tile_b["cap"].setText(label_b)
        self._tile_b["val"].setText(f"{counts[key_b]:,}" if active else "—")
        axis = "Vertical" if orientation == "vertical" else "Horizontal"
        self._geom.setText(f"{axis} · {position * 100:.0f}%")
        if active:
            self._total.setText(
                f"Total crossings · {total:,}   ·   image-plane estimate"
            )
            self._hint.hide()
        else:
            self._total.setText("Line counting disabled")
            self._hint.show()


# --------------------------------------------------------------------------
# Toast notification
# --------------------------------------------------------------------------


class Toast(QFrame):
    """Non-interactive status notification anchored by the main window."""

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setStyleSheet("background: transparent; border: none;")
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self._card = QFrame()
        self._card.setObjectName("ToastCard")
        cl = QHBoxLayout(self._card)
        cl.setContentsMargins(12, 8, 16, 8)
        cl.setSpacing(9)
        self._dot = _Dot(color=ACCENT, size=8)
        cl.addWidget(self._dot)
        self._label = QLabel("")
        self._label.setStyleSheet(
            "color: #EDF3FA; font-size: 9.8pt; font-weight: 600; background: transparent;"
        )
        cl.addWidget(self._label)
        lay.addWidget(self._card)
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self.hide)
        self._extra_bottom = 0
        self._anim = QPropertyAnimation(self, b"windowOpacity", self)
        self._anim.setDuration(160)
        self._anim.setStartValue(0.0)
        self._anim.setEndValue(1.0)
        self._anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self.hide()
        self.adjustSize()

    def show_message(self, level: str, message: str, duration_ms: int = 3200) -> None:
        tone = {
            "info": (ACCENT, "rgba(34, 211, 238, 0.55)"),
            "warn": (WARN, "rgba(251, 191, 36, 0.55)"),
            "error": (DANGER, "rgba(248, 113, 113, 0.60)"),
        }.get(level, (ACCENT, "rgba(34, 211, 238, 0.55)"))
        dot, border = tone
        self._dot.set_color(dot)
        self._label.setText(str(message))
        self._card.setStyleSheet(
            "QFrame#ToastCard { background: #17222F; border: 1px solid %s; border-radius: 11px; }"
            % border
        )
        self.adjustSize()
        self.reposition()
        self.setWindowOpacity(1.0)
        self.show()
        self.raise_()
        self._anim.stop()
        self._anim.start()
        self._timer.start(duration_ms)

    def set_extra_bottom(self, px: int) -> None:
        """Lift the toast when extra chrome (e.g. exhibition strip) is shown."""
        self._extra_bottom = max(0, int(px))

    def reposition(self, extra_bottom: int = 0) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        self.adjustSize()
        x = (parent.width() - self.width()) // 2
        y = parent.height() - self.height() - 86 - extra_bottom - self._extra_bottom
        self.move(max(8, x), max(8, y))
