"""OpenCV/NumPy + Pillow frame annotator (no Qt).

Renders tracked boxes, class/ID pills, fading motion trails, motion arrows,
the virtual counting line and a compact HUD onto the BGR frame. The same
annotated frame is displayed in the UI, saved in snapshots and recorded.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .config import AppConfig, PROJECT_ROOT
from .tracking import TrackState, track_color

log = logging.getLogger("visiontrack.renderer")

ACCENT = (34, 211, 238)
TEXT_LIGHT = (232, 238, 246)
TEXT_DARK = (9, 14, 20)
HUD_BG = (8, 12, 18, 178)
PILL_DARK = (8, 12, 18, 210)
REC_RED = (225, 29, 72)

_FONT_DIRS = (
    Path("/usr/share/fonts/truetype/dejavu"),
    Path("/usr/share/fonts/truetype/lato"),
    PROJECT_ROOT / "assets" / "fonts",
)
# DejaVu is first choice for on-frame drawing: its condensed faces are crisp
# and render ~4x faster in FreeType than Lato (kept for the Qt interface).
_FONT_CANDIDATES: dict[str, tuple[str, ...]] = {
    "regular": ("DejaVuSansCondensed.ttf", "DejaVuSans.ttf", "Lato-Regular.ttf"),
    "medium": ("DejaVuSansCondensed.ttf", "DejaVuSans.ttf", "Lato-Medium.ttf"),
    "semibold": ("DejaVuSansCondensed-Bold.ttf", "DejaVuSans-Bold.ttf", "Lato-Semibold.ttf"),
    "bold": ("DejaVuSansCondensed-Bold.ttf", "DejaVuSans-Bold.ttf", "Lato-Bold.ttf"),
}


@lru_cache(maxsize=64)
def _font(
    size: int, weight: str = "semibold"
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    size = max(8, int(size))
    for directory in _FONT_DIRS:
        for filename in _FONT_CANDIDATES.get(weight, _FONT_CANDIDATES["regular"]):
            path = directory / filename
            if path.exists():
                try:
                    try:
                        return ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.BASIC)
                    except (TypeError, ValueError):
                        return ImageFont.truetype(str(path), size)
                except OSError:
                    continue
    try:
        return ImageFont.load_default(size=size)  # Pillow >= 10.1
    except TypeError:  # pragma: no cover - very old Pillow
        return ImageFont.load_default()


def _clamp(value: float, lo: float, hi: float) -> float:
    if hi < lo:
        hi = lo
    return max(lo, min(hi, value))


@dataclass
class RenderOptions:
    show_boxes: bool = True
    show_labels: bool = True
    show_conf: bool = True
    show_ids: bool = True
    show_trails: bool = True
    show_arrows: bool = True
    show_hud: bool = True
    exhibition: bool = False
    trail_thickness: int = 2
    motion_threshold: float = 12.0

    @classmethod
    def from_config(cls, cfg: AppConfig) -> "RenderOptions":
        if cfg.exhibition:
            # Presentation preset: everything that tells the story, larger labels.
            return cls(
                show_boxes=True,
                show_labels=True,
                show_conf=True,
                show_ids=True,
                show_trails=True,
                show_arrows=True,
                show_hud=True,
                exhibition=True,
                trail_thickness=max(2, int(cfg.trail_thickness)),
                motion_threshold=float(cfg.motion_threshold),
            )
        return cls(
            show_boxes=cfg.show_boxes,
            show_labels=cfg.show_labels,
            show_conf=cfg.show_conf,
            show_ids=cfg.show_ids,
            show_trails=cfg.show_trails,
            show_arrows=cfg.show_arrows,
            show_hud=cfg.show_hud,
            exhibition=False,
            trail_thickness=cfg.trail_thickness,
            motion_threshold=cfg.motion_threshold,
        )


@dataclass
class HudInfo:
    fps: float = 0.0
    latency_ms: float = 0.0
    recording: bool = False
    recording_elapsed_s: float = 0.0
    paused: bool = False


def _fmt_clock(seconds: float) -> str:
    seconds = max(0, int(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


class _Canvas:
    """Mutable drawing context for one frame."""

    def __init__(self, frame_rgb: np.ndarray):
        self.h, self.w = frame_rgb.shape[:2]
        self.base = Image.fromarray(frame_rgb)  # RGB; written in place
        self.base_draw = ImageDraw.Draw(self.base)
        self.overlay = Image.new("RGBA", (self.w, self.h), (0, 0, 0, 0))
        self.draw = ImageDraw.Draw(self.overlay, "RGBA")
        self.s = _clamp(self.w / 900.0, 0.9, 1.5)
        self.label_scale = 1.3 if False else 1.0  # set by renderer when exhibition

    def px(self, value: float, minimum: float = 0.0) -> float:
        return max(minimum, value * self.s)

    # -- text helpers ----------------------------------------------------
    def pill(
        self,
        draw: ImageDraw.ImageDraw,
        x: float,
        y: float,
        text: str,
        font: Any,
        bg: tuple[int, int, int, int],
        fg: tuple[int, int, int, int],
        *,
        pad_x: float,
        pad_y: float,
        radius: float,
        outline: tuple[int, int, int, int] | None = None,
        outline_width: int = 1,
    ) -> tuple[float, float, float, float]:
        bbox = draw.textbbox((0, 0), text, font=font, anchor="lt")
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        x0, y0 = x, y
        x1, y1 = x + tw + pad_x * 2, y + th + pad_y * 2
        draw.rounded_rectangle(
            (x0, y0, x1, y1),
            radius=radius,
            fill=bg,
            outline=outline,
            width=outline_width,
        )
        draw.text(
            (x0 + pad_x - bbox[0], y0 + pad_y - bbox[1]),
            text,
            font=font,
            fill=fg,
            anchor="lt",
        )
        return x0, y0, x1, y1


def _label_text(track: Any, options: RenderOptions) -> str:
    parts: list[str] = []
    if options.show_ids and getattr(track, "id", None) is not None:
        parts.append(f"#{int(track.id)}")
    cls_name = str(getattr(track, "cls_name", "object"))
    parts.append(cls_name)
    if options.show_conf:
        parts.append(f"{float(getattr(track, 'confidence', 0.0)) * 100.0:.0f}%")
    return "  ".join(parts)


def _draw_trails(
    c: _Canvas,
    trails: dict[int, list[tuple[float, float, float]]],
    now: float,
    options: RenderOptions,
) -> None:
    if not trails or not options.show_trails:
        return
    thickness = max(1, int(options.trail_thickness))
    if options.exhibition:
        thickness = max(2, thickness)
    for tid, points in trails.items():
        if len(points) < 2:
            continue
        color = track_color(int(tid))
        t0, t1 = points[0][2], points[-1][2]
        span = max(t1 - t0, 1e-3)
        pts = [
            (_clamp(float(x), 0, c.w - 1), _clamp(float(y), 0, c.h - 1))
            for x, y, _ in points
        ]
        for i in range(1, len(pts)):
            recency = max(0.0, min(1.0, (points[i][2] - t0) / span))
            age_factor = (
                max(0.35, min(1.0, (now - points[i][2]) / 0.6 + 1.0))
                if now >= points[i][2]
                else 1.0
            )
            width = max(
                1, int(round(thickness * c.s * (0.55 + 0.55 * recency) * age_factor))
            )
            alpha = int(24 + 190 * (recency**1.35))
            # Dark underlay keeps trails legible on bright footage.
            if width >= 2:
                c.draw.line([pts[i - 1], pts[i]], fill=(4, 8, 12, 70), width=width + 2)
            c.draw.line([pts[i - 1], pts[i]], fill=(*color, alpha), width=width)
        # Bright head dot.
        hx, hy = pts[-1]
        r = max(2.0, thickness * c.s * 0.95)
        c.draw.ellipse((hx - r, hy - r, hx + r, hy + r), fill=(*color, 235))


def _draw_arrow(c: _Canvas, track: Any, options: RenderOptions) -> None:
    speed = float(getattr(track, "speed", 0.0))
    if speed < options.motion_threshold or speed <= 1e-6:
        return
    bbox = track.bbox
    cx = (bbox[0] + bbox[2]) * 0.5
    cy = (bbox[1] + bbox[3]) * 0.5
    dx = float(track.vx) / speed
    dy = float(track.vy) / speed
    min_len = 22.0 * c.s
    max_len = 0.12 * min(c.w, c.h)
    length = _clamp(speed * 0.20 * c.s + 8.0 * c.s, min_len, max_len)
    # Keep the tip inside the frame.
    room = 4.0
    if dx > 1e-6:
        length = min(length, (c.w - room - cx) / dx)
    elif dx < -1e-6:
        length = min(length, (cx - room) / -dx)
    if dy > 1e-6:
        length = min(length, (c.h - room - cy) / dy)
    elif dy < -1e-6:
        length = min(length, (cy - room) / -dy)
    if length < 8.0:
        return
    color = track_color(int(track.id))
    tip = (cx + dx * length, cy + dy * length)
    shaft_w = max(2, int(round(3.0 * c.s)))
    c.draw.line(
        [(cx, cy), (tip[0] - dx * length * 0.25, tip[1] - dy * length * 0.25)],
        fill=(4, 8, 12, 110),
        width=shaft_w + 2,
    )
    c.draw.line(
        [(cx, cy), (tip[0] - dx * length * 0.25, tip[1] - dy * length * 0.25)],
        fill=(*color, 235),
        width=shaft_w,
    )
    head_len = _clamp(length * 0.42, 10.0 * c.s, 26.0 * c.s)
    half_w = head_len * 0.45
    px, py = -dy, dx
    base_x, base_y = tip[0] - dx * head_len, tip[1] - dy * head_len
    tri = [
        tip,
        (base_x + px * half_w, base_y + py * half_w),
        (base_x - px * half_w, base_y - py * half_w),
    ]
    c.draw.polygon(tri, fill=(*color, 245), outline=(4, 8, 12, 150))


def _draw_track(c: _Canvas, track: Any, options: RenderOptions) -> None:
    x1, y1, x2, y2 = (float(v) for v in track.bbox)
    x1 = _clamp(x1, 0, c.w - 1)
    y1 = _clamp(y1, 0, c.h - 1)
    x2 = _clamp(x2, x1 + 1, c.w - 1)
    y2 = _clamp(y2, y1 + 1, c.h - 1)
    color = track_color(int(track.id))
    moving = float(track.speed) >= options.motion_threshold
    s = c.s

    if options.show_boxes:
        # Soft full outline (overlay, semi-transparent) + solid corner brackets.
        line_w = max(1, int(round(1.6 * s * (1.5 if moving else 1.0))))
        c.draw.rectangle(
            (x1, y1, x2, y2), outline=(*color, 130 if moving else 105), width=line_w
        )
        bw, bh = x2 - x1, y2 - y1
        bracket_len = _clamp(
            0.24 * min(bw, bh), 9.0 * s, 0.42 * min(bw, bh) if min(bw, bh) > 4 else 0
        )
        thickness = max(2, int(round((4.2 if moving else 3.0) * s)))
        r = thickness * 0.5
        corners = (
            ((x1, y1), (1, 1)),
            ((x2, y1), (-1, 1)),
            ((x1, y2), (1, -1)),
            ((x2, y2), (-1, -1)),
        )
        under = thickness + 2
        for corner, (sx, sy) in corners:
            hx, hy = corner
            c.draw.line(
                [(hx, hy), (hx + sx * bracket_len, hy)],
                fill=(4, 8, 12, 110),
                width=under,
            )
            c.draw.line(
                [(hx, hy), (hx, hy + sy * bracket_len)],
                fill=(4, 8, 12, 110),
                width=under,
            )
            c.draw.line(
                [(hx, hy), (hx + sx * bracket_len, hy)],
                fill=(*color, 250),
                width=thickness,
            )
            c.draw.line(
                [(hx, hy), (hx, hy + sy * bracket_len)],
                fill=(*color, 250),
                width=thickness,
            )

    if options.show_labels:
        text = _label_text(track, options)
        font_size = int(round(14.0 * s * (1.34 if options.exhibition else 1.0)))
        font = _font(font_size, "bold" if options.exhibition else "semibold")
        bbox = c.draw.textbbox((0, 0), text, font=font, anchor="lt")
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad_x, pad_y = (
            7.0 * s * (1.1 if options.exhibition else 1.0),
            4.0 * s * (1.15 if options.exhibition else 1.0),
        )
        gap = 4.0 * s
        pill_w, pill_h = tw + pad_x * 2, th + pad_y * 2
        px = _clamp(x1, 3.0, max(3.0, c.w - pill_w - 3.0))
        py = y1 - pill_h - gap
        if py < 3.0:
            py = _clamp(y1 + gap, 3.0, max(3.0, c.h - pill_h - 3.0))
        c.draw.rounded_rectangle(
            (px, py, px + pill_w, py + pill_h),
            radius=max(3.0, 4.5 * s),
            fill=(*color, 242),
            outline=(6, 10, 15, 170),
            width=1,
        )
        c.draw.text(
            (px + pad_x - bbox[0], py + pad_y - bbox[1]),
            text,
            font=font,
            fill=(*TEXT_DARK, 255),
            anchor="lt",
        )


def _draw_crossing(c: _Canvas, crossing: Any) -> None:
    if crossing is None:
        return
    orientation = crossing.orientation
    position = float(crossing.position)
    counts = crossing.counts
    s = c.s
    accent = ACCENT
    line_w = max(2, int(round(2.0 * s)))
    dash, gap = 12.0 * s, 8.0 * s
    if orientation == "horizontal":
        y = _clamp(position * c.h, 1, c.h - 2)
        x = 4.0
        while x < c.w - 4:
            x_end = min(c.w - 4, x + dash)
            c.draw.line([(x, y), (x_end, y)], fill=(4, 8, 12, 120), width=line_w + 2)
            c.draw.line([(x, y), (x_end, y)], fill=(*accent, 205), width=line_w)
            x += dash + gap
        pieces = [
            ("down", "Down", int(counts.get("down", 0))),
            ("up", "Up", int(counts.get("up", 0))),
        ]
    else:
        x = _clamp(position * c.w, 1, c.w - 2)
        y = 4.0
        while y < c.h - 4:
            y_end = min(c.h - 4, y + dash)
            c.draw.line([(x, y), (x, y_end)], fill=(4, 8, 12, 120), width=line_w + 2)
            c.draw.line([(x, y), (x, y_end)], fill=(*accent, 205), width=line_w)
            y += dash + gap
        pieces = [
            ("right", "Right", int(counts.get("right", 0))),
            ("left", "Left", int(counts.get("left", 0))),
        ]

    font_size = int(round(13.0 * s * (1.22 if c.label_scale > 1.0 else 1.0)))
    font = _font(font_size, "bold")
    tri = max(4.0, font_size * 0.36)
    item_gap = 10.0 * s
    inner_gap = 5.0 * s
    pad_x, pad_y = 10.0 * s, 6.0 * s
    text_sizes = []
    for _, label, value in pieces:
        bbox = c.draw.textbbox((0, 0), f"{label} {value}", font=font, anchor="lt")
        text_sizes.append((bbox[2] - bbox[0], bbox[3] - bbox[1]))
    item_widths = [tri * 2 + inner_gap + tw for tw, _ in text_sizes]
    pill_w = sum(item_widths) + item_gap + pad_x * 2
    pill_h = max(th for _, th in text_sizes) + pad_y * 2
    if orientation == "horizontal":
        px = 12.0 * s
        py = y - pill_h - 8.0 * s
        if py < 6.0:
            py = min(c.h - pill_h - 6.0, y + 8.0 * s)
    else:
        px = x - pill_w * 0.5
        py = c.h - pill_h - 12.0 * s
    px = _clamp(px, 4.0, max(4.0, c.w - pill_w - 4.0))
    py = _clamp(py, 4.0, max(4.0, c.h - pill_h - 4.0))
    c.draw.rounded_rectangle(
        (px, py, px + pill_w, py + pill_h),
        radius=pill_h * 0.32,
        fill=PILL_DARK,
        outline=(*accent, 165),
        width=1,
    )
    cx = px + pad_x
    cy = py + pill_h * 0.5
    for idx, (kind, label, value) in enumerate(pieces):
        tcx = cx + tri
        if kind in ("down", "right"):
            pts = [
                (tcx - tri, cy - tri * 0.72),
                (tcx + tri, cy - tri * 0.72),
                (tcx, cy + tri * 0.8),
            ]
        else:
            pts = [
                (tcx - tri, cy + tri * 0.72),
                (tcx + tri, cy + tri * 0.72),
                (tcx, cy - tri * 0.8),
            ]
        c.draw.polygon(pts, fill=(*accent, 255))
        text = f"{label} {value}"
        bbox = c.draw.textbbox((0, 0), text, font=font, anchor="lt")
        c.draw.text(
            (cx + tri * 2 + inner_gap - bbox[0], py + pad_y - bbox[1]),
            text,
            font=font,
            fill=(*TEXT_LIGHT, 255),
            anchor="lt",
        )
        cx += item_widths[idx] + item_gap


def _draw_hud(c: _Canvas, info: HudInfo, options: RenderOptions) -> None:
    s = c.s * (1.12 if options.exhibition else 1.0)
    if options.show_hud:
        font = _font(int(round(12.5 * s)), "semibold")
        chips: list[str] = [f"{c.w}×{c.h}"]
        if info.fps and info.fps > 0:
            chips.append(f"{info.fps:.1f} FPS")
        if info.latency_ms and info.latency_ms > 0:
            chips.append(f"{info.latency_ms:.0f} ms")
        pad_x, pad_y, gap, margin = 8.0 * s, 4.5 * s, 6.0 * s, 12.0 * s
        x = margin
        for chip in chips:
            x0, y0, x1, y1 = c.pill(
                c.draw,
                x,
                margin,
                chip,
                font,
                HUD_BG,
                (*TEXT_LIGHT, 240),
                pad_x=pad_x,
                pad_y=pad_y,
                radius=5.0 * s,
            )
            x = x1 + gap
    if info.recording:
        font = _font(int(round(13.0 * s)), "bold")
        text = f"REC  {_fmt_clock(info.recording_elapsed_s)}"
        bbox = c.draw.textbbox((0, 0), text, font=font, anchor="lt")
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        pad_x, pad_y, margin = 10.0 * s, 5.0 * s, 12.0 * s
        dot_r = 4.5 * s
        pill_w = pad_x * 2 + dot_r * 2 + 7.0 * s + tw
        pill_h = th + pad_y * 2
        x1 = c.w - margin
        x0 = x1 - pill_w
        y0 = margin
        c.draw.rounded_rectangle(
            (x0, y0, x1, y0 + pill_h), radius=pill_h * 0.3, fill=(*REC_RED, 235)
        )
        cy = y0 + pill_h * 0.5
        c.draw.ellipse(
            (x0 + pad_x, cy - dot_r, x0 + pad_x + dot_r * 2, cy + dot_r),
            fill=(255, 255, 255, 245),
        )
        c.draw.text(
            (x0 + pad_x + dot_r * 2 + 7.0 * s - bbox[0], y0 + pad_y - bbox[1]),
            text,
            font=font,
            fill=(255, 255, 255, 255),
            anchor="lt",
        )


def render_frame(
    frame_bgr: np.ndarray,
    tracks: Iterable[Any] | None = None,
    trails: dict[int, list[tuple[float, float, float]]] | None = None,
    options: RenderOptions | None = None,
    *,
    crossing: Any = None,
    hud: HudInfo | None = None,
    now: float | None = None,
) -> np.ndarray:
    """Return an annotated copy of `frame_bgr` (BGR uint8).

    Never raises for drawing problems: if annotation fails the original frame
    is returned (a warning is logged) so the live feed keeps running.
    """
    if (
        frame_bgr is None
        or not isinstance(frame_bgr, np.ndarray)
        or frame_bgr.size == 0
    ):
        return frame_bgr
    options = options or RenderOptions()
    frame = frame_bgr
    if frame.dtype != np.uint8:
        frame = np.clip(frame, 0, 255).astype(np.uint8)
    if frame.ndim == 2:
        frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    if frame.shape[2] == 4:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
    try:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        c = _Canvas(rgb)
        c.label_scale = 1.3 if options.exhibition else 1.0
        now = float(now) if now is not None else 0.0
        track_list = [t for t in (tracks or []) if getattr(t, "visible", True)]

        _draw_trails(c, trails or {}, now, options)
        for track in track_list:
            try:
                if options.show_arrows:
                    _draw_arrow(c, track, options)
                _draw_track(c, track, options)
            except Exception:  # one bad track must not kill the frame
                log.debug("Skipping malformed track entry", exc_info=True)
        _draw_crossing(c, crossing)
        _draw_hud(c, hud or HudInfo(), options)

        # Composite overlay layers (in order) onto the RGB base.
        c.base.paste(c.overlay, (0, 0), c.overlay)
        out_rgb = np.asarray(c.base)
        out = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
        return np.ascontiguousarray(out)
    except Exception:
        log.exception("Annotation failed; showing the raw frame")
        return frame.copy()
