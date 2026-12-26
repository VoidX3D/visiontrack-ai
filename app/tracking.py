"""Tracking state + bounded motion-trail history (no UI or rendering imports).

ByteTrack (via Ultralytics) provides the raw track IDs. This module keeps the
presentation/analytics-side state: smoothed image-plane velocity, direction,
visible vs recently-lost status, and trail point history keyed by track ID.
"""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Iterable

# Distinct, bright colors for tracks (RGB). Index = track_id % len(palette).
TRACK_PALETTE: tuple[tuple[int, int, int], ...] = (
    (34, 211, 238),  # cyan
    (251, 191, 36),  # amber
    (74, 222, 128),  # green
    (244, 114, 182),  # pink
    (167, 139, 250),  # violet
    (251, 146, 60),  # orange
    (56, 189, 248),  # sky
    (163, 230, 53),  # lime
    (248, 113, 113),  # coral
    (45, 212, 191),  # teal
    (250, 204, 21),  # yellow
    (192, 132, 252),  # lavender
)

_DIRECTIONS = (
    "Right",
    "Up-Right",
    "Up",
    "Up-Left",
    "Left",
    "Down-Left",
    "Down",
    "Down-Right",
)


def track_color(track_id: int) -> tuple[int, int, int]:
    return TRACK_PALETTE[int(track_id) % len(TRACK_PALETTE)]


@dataclass(slots=True)
class Detection:
    """One detector output box, in pixel coordinates of the source frame."""

    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    cls_id: int
    cls_name: str
    track_id: int | None = None

    @property
    def center(self) -> tuple[float, float]:
        return (self.x1 + self.x2) * 0.5, (self.y1 + self.y2) * 0.5

    def clamped(self, width: int, height: int) -> "Detection":
        x1 = min(max(self.x1, 0.0), float(width - 1))
        y1 = min(max(self.y1, 0.0), float(height - 1))
        x2 = min(max(self.x2, x1 + 1.0), float(width))
        y2 = min(max(self.y2, y1 + 1.0), float(height))
        return Detection(
            x1, y1, x2, y2, self.conf, self.cls_id, self.cls_name, self.track_id
        )


@dataclass
class TrackState:
    """Smoothed state for one tracked object."""

    id: int
    cls_id: int
    cls_name: str
    bbox: tuple[float, float, float, float]
    confidence: float
    first_seen: float
    last_seen: float
    visible: bool = True
    hits: int = 1
    vx: float = 0.0  # pixels / second (image plane / frame)
    vy: float = 0.0
    speed: float = 0.0  # px/s, NOT calibrated real-world speed
    direction: str = "Still"
    uid: int = 0  # epoch-tagged unique key: epoch * 1_000_000 + id

    @property
    def center(self) -> tuple[float, float]:
        return (self.bbox[0] + self.bbox[2]) * 0.5, (self.bbox[1] + self.bbox[3]) * 0.5

    @property
    def color(self) -> tuple[int, int, int]:
        return TRACK_PALETTE[self.id % len(TRACK_PALETTE)]

    def is_moving(self, threshold: float) -> bool:
        return self.speed >= threshold


class TrackManager:
    """Maintains TrackState objects for ByteTrack IDs.

    `visible` means "matched in the most recent processed frame"; unmatched
    tracks become `visible=False` (recently lost) immediately and are removed
    once they have been missing for `forget_timeout_s`.
    """

    def __init__(
        self,
        forget_timeout_s: float = 2.0,
        motion_threshold: float = 12.0,
        ema_tau_s: float = 0.25,
    ):
        self.forget_timeout_s = float(forget_timeout_s)
        self.motion_threshold = float(motion_threshold)
        self.ema_tau_s = float(ema_tau_s)
        self.epoch = 0
        self._tracks: dict[int, TrackState] = {}

    def set_epoch(self, epoch: int) -> None:
        """Tag newly created tracks so reused ByteTrack IDs stay distinct in analytics."""
        self.epoch = int(epoch)

    def configure(
        self,
        *,
        forget_timeout_s: float | None = None,
        motion_threshold: float | None = None,
    ) -> None:
        if forget_timeout_s is not None:
            self.forget_timeout_s = float(forget_timeout_s)
        if motion_threshold is not None:
            self.motion_threshold = float(motion_threshold)
            for st in self._tracks.values():
                st.direction = self._direction(st.vx, st.vy, st.speed)

    def clear(self) -> None:
        self._tracks.clear()

    def __len__(self) -> int:
        return len(self._tracks)

    def update(self, detections: Iterable[Detection], now: float) -> list[TrackState]:
        """Apply one frame of detections. Returns newly created track states."""
        seen: set[int] = set()
        created: list[TrackState] = []
        for det in detections:
            if det.track_id is None:
                continue
            tid = int(det.track_id)
            if (
                tid in seen
            ):  # defensive: duplicate IDs in one frame must not double-count
                continue
            seen.add(tid)
            cx, cy = det.center
            st = self._tracks.get(tid)
            if st is None:
                st = TrackState(
                    id=tid,
                    cls_id=det.cls_id,
                    cls_name=det.cls_name,
                    bbox=(det.x1, det.y1, det.x2, det.y2),
                    confidence=det.conf,
                    first_seen=now,
                    last_seen=now,
                    uid=self.epoch * 1_000_000 + tid,
                )
                self._tracks[tid] = st
                created.append(st)
            else:
                dt = now - st.last_seen
                if dt > 1e-3:
                    pcx, pcy = st.center
                    inst_vx = (cx - pcx) / dt
                    inst_vy = (cy - pcy) / dt
                    alpha = 1.0 - math.exp(-dt / self.ema_tau_s)
                    st.vx += alpha * (inst_vx - st.vx)
                    st.vy += alpha * (inst_vy - st.vy)
                st.bbox = (det.x1, det.y1, det.x2, det.y2)
                st.cls_id = det.cls_id
                st.cls_name = det.cls_name
                st.confidence = det.conf
                st.last_seen = now
                st.visible = True
                st.hits += 1
            st.speed = math.hypot(st.vx, st.vy)
            st.direction = self._direction(st.vx, st.vy, st.speed)

        expired: list[int] = []
        for tid, st in self._tracks.items():
            if tid in seen:
                continue
            st.visible = False
            if now - st.last_seen > self.forget_timeout_s:
                expired.append(tid)
        for tid in expired:
            del self._tracks[tid]
        return created

    def _direction(self, vx: float, vy: float, speed: float) -> str:
        if speed < self.motion_threshold:
            return "Still"
        # Image coordinates have y pointing down; report compass-style direction.
        angle = math.degrees(math.atan2(-vy, vx))  # 0° = right, 90° = up
        index = int(((angle + 22.5) % 360.0) // 45.0)
        return _DIRECTIONS[index]

    # -- queries ---------------------------------------------------------
    def visible_tracks(self) -> list[TrackState]:
        return sorted(
            (t for t in self._tracks.values() if t.visible), key=lambda t: t.id
        )

    def lost_tracks(self) -> list[TrackState]:
        return sorted(
            (t for t in self._tracks.values() if not t.visible), key=lambda t: t.id
        )

    def all_tracks(self) -> list[TrackState]:
        return sorted(self._tracks.values(), key=lambda t: t.id)

    @property
    def visible_count(self) -> int:
        return sum(1 for t in self._tracks.values() if t.visible)

    @property
    def lost_count(self) -> int:
        return sum(1 for t in self._tracks.values() if not t.visible)


class TrailStore:
    """Bounded per-ID trails of bbox centers (x, y, timestamp).

    Trails are independent of rendering: they are always updated so toggling
    "Trails" in the UI shows history immediately. History is bounded by both
    point count (`max_points`) and age (`max_age_s`).
    """

    def __init__(
        self,
        max_points: int = 48,
        max_age_s: float = 1.6,
        gap_reset_s: float = 0.7,
        max_tracks: int = 512,
    ):
        self.max_points = max(2, int(max_points))
        self.max_age_s = float(max_age_s)
        self.gap_reset_s = float(gap_reset_s)
        self.max_tracks = max(16, int(max_tracks))
        self._trails: dict[int, Deque[tuple[float, float, float]]] = {}
        self._now = 0.0

    def configure(
        self, *, max_points: int | None = None, max_age_s: float | None = None
    ) -> None:
        if max_points is not None:
            new_max = max(2, int(max_points))
            if new_max != self.max_points:
                self.max_points = new_max
                # deque.maxlen is read-only: rebuild bounded histories, keeping
                # only the most recent points when shrinking.
                for tid, trail in list(self._trails.items()):
                    self._trails[tid] = deque(trail, maxlen=new_max)
        if max_age_s is not None:
            self.max_age_s = max(0.05, float(max_age_s))
        self.prune(self._now)

    def clear(self) -> None:
        self._trails.clear()

    def __len__(self) -> int:
        return len(self._trails)

    def add(self, track_id: int, x: float, y: float, now: float) -> None:
        self._now = max(self._now, float(now))
        trail = self._trails.get(track_id)
        if trail is None:
            if len(self._trails) >= self.max_tracks:
                oldest = min(
                    self._trails,
                    key=lambda k: self._trails[k][-1][2] if self._trails[k] else 0.0,
                )
                del self._trails[oldest]
            trail = deque(maxlen=self.max_points)
            self._trails[track_id] = trail
        elif trail and (now - trail[-1][2]) > self.gap_reset_s:
            # Re-acquired after a gap: do not draw a misleading straight line.
            trail.clear()
        trail.append((float(x), float(y), float(now)))
        self._trim(trail, now)

    def _trim(self, trail: deque, now: float) -> None:
        cutoff = now - self.max_age_s
        while trail and trail[0][2] < cutoff:
            trail.popleft()

    def prune(self, now: float, *, keep_ids: set[int] | None = None) -> None:
        """Drop stale points; drop trails for IDs no longer kept."""
        self._now = max(self._now, float(now))
        for tid in list(self._trails):
            trail = self._trails[tid]
            self._trim(trail, now)
            if not trail or (keep_ids is not None and tid not in keep_ids):
                del self._trails[tid]

    def points_for(self, track_id: int) -> list[tuple[float, float, float]]:
        return list(self._trails.get(track_id, ()))

    def snapshot(self, now: float) -> dict[int, list[tuple[float, float, float]]]:
        """Copies of drawable trails (>= 2 points), with stale points pruned."""
        for trail in self._trails.values():
            self._trim(trail, now)
        return {tid: list(tr) for tid, tr in self._trails.items() if len(tr) >= 2}

    def total_points(self) -> int:
        return sum(len(t) for t in self._trails.values())
