"""Session analytics + virtual-line directional counting (no Qt imports).

All numbers here are measured from the live pipeline. Speed / motion metrics
are image-plane (pixels, seconds) unless a calibration step exists — never
real-world units.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Iterable

CROSS_DIRECTIONS = ("up", "down", "left", "right")


class CrossingLine:
    """A virtual line across the frame with hysteresis-based directional counting.

    Track centers are normalized to 0..1. For a horizontal line, y increases
    downward, so moving from above to below counts as "down" (and vice versa).
    For a vertical line, left->right counts as "right".

    Hysteresis: a side is only confirmed once the center leaves a dead-band of
    +/- `hysteresis` around the line. The side must flip to the opposite
    confirmed side before a crossing is counted, which prevents jitter at the
    boundary from producing duplicate counts.
    """

    def __init__(
        self,
        orientation: str = "horizontal",
        position: float = 0.55,
        hysteresis: float = 0.012,
        presence_timeout_s: float = 4.0,
    ):
        self.orientation = (
            orientation if orientation in ("horizontal", "vertical") else "horizontal"
        )
        self.position = float(position)
        self.hysteresis = float(hysteresis)
        self.presence_timeout_s = float(presence_timeout_s)
        self.counts: dict[str, int] = {d: 0 for d in CROSS_DIRECTIONS}
        self._side: dict[int, int] = {}
        self._last_seen: dict[int, float] = {}

    def reset_state(self) -> None:
        """Forget per-track sides (e.g. after a tracker reset). Counts stay."""
        self._side.clear()
        self._last_seen.clear()

    def reset(self) -> None:
        self._side.clear()
        self._last_seen.clear()
        for key in self.counts:
            self.counts[key] = 0

    def configure(
        self, orientation: str | None = None, position: float | None = None
    ) -> bool:
        """Update line geometry. Returns True when geometry changed (counts reset)."""
        changed = False
        if (
            orientation is not None
            and orientation in ("horizontal", "vertical")
            and orientation != self.orientation
        ):
            self.orientation = orientation
            changed = True
        if position is not None and abs(float(position) - self.position) > 1e-6:
            self.position = float(position)
            changed = True
        if changed:
            self.reset()
        return changed

    def _prune(self, now: float) -> None:
        if not self._last_seen:
            return
        stale = [
            tid
            for tid, t in self._last_seen.items()
            if now - t > self.presence_timeout_s
        ]
        for tid in stale:
            self._last_seen.pop(tid, None)
            self._side.pop(tid, None)

    def signed_distance(self, nx: float, ny: float) -> float:
        return (
            (ny - self.position)
            if self.orientation == "horizontal"
            else (nx - self.position)
        )

    def update(self, track_id: int, nx: float, ny: float, now: float) -> str | None:
        """Feed a track center; returns 'up'/'down'/'left'/'right' on a new crossing."""
        self._prune(now)
        self._last_seen[track_id] = now
        d = self.signed_distance(nx, ny)
        if d > self.hysteresis:
            side = 1
        elif d < -self.hysteresis:
            side = -1
        else:
            return None  # inside the dead-band: keep the last confirmed side
        prev = self._side.get(track_id)
        if prev is None:
            self._side[track_id] = side
            return None
        if side == prev:
            return None
        self._side[track_id] = side
        if self.orientation == "horizontal":
            direction = "down" if side > 0 else "up"
        else:
            direction = "right" if side > 0 else "left"
        self.counts[direction] += 1
        return direction

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    def counts_snapshot(self) -> dict[str, Any]:
        return {
            "enabled": True,
            "orientation": self.orientation,
            "position": self.position,
            "up": self.counts["up"],
            "down": self.counts["down"],
            "left": self.counts["left"],
            "right": self.counts["right"],
            "total": self.total,
        }


class SessionAnalytics:
    """Thread-safe session metrics: current/cumulative counts, FPS, latency,
    class distribution, history samples and a bounded event log."""

    def __init__(
        self,
        crossing: CrossingLine | None = None,
        *,
        fps_window: int = 30,
        latency_window: int = 30,
        sample_interval_s: float = 0.25,
        max_samples: int = 240,
        max_events: int = 60,
    ):
        self._lock = threading.RLock()
        self.crossing = crossing or CrossingLine()
        self._fps_window = int(fps_window)
        self._latency_window = int(latency_window)
        self.sample_interval_s = float(sample_interval_s)
        self._max_samples = int(max_samples)
        self._max_events = int(max_events)
        self.reset()

    # ------------------------------------------------------------------ #
    def reset(
        self, now: float | None = None, *, message: str | None = "Session started"
    ) -> None:
        with self._lock:
            now = time.perf_counter() if now is None else float(now)
            self._t0_perf = now
            self._t0_epoch = time.time()
            self._frame_times: deque[float] = deque(maxlen=self._fps_window)
            self._latencies: deque[float] = deque(maxlen=self._latency_window)
            self.detections_total = 0
            self.frames_processed = 0
            self.unique_ids: set[int] = set()
            self.class_counts: dict[str, int] = {}
            self.visible_count = 0
            self.lost_count = 0
            self.fps = 0.0
            self.avg_latency_ms = 0.0
            self.elapsed_s = 0.0
            self._history: deque[tuple[float, int]] = deque(maxlen=self._max_samples)
            self._last_sample: float | None = None
            self._events: deque[dict[str, Any]] = deque(maxlen=self._max_events)
            self._event_seq = 0
            self._sample_seq = 0
            self.crossing.reset()
            if message:
                self._push_event_locked("system", message)

    def _push_event_locked(
        self, kind: str, message: str, track_id: int | None = None
    ) -> dict[str, Any]:
        self._event_seq += 1
        epoch = time.time()
        event = {
            "seq": self._event_seq,
            "epoch": epoch,
            "clock": time.strftime("%H:%M:%S", time.localtime(epoch)),
            "kind": kind,
            "message": message,
            "track_id": track_id,
        }
        self._events.append(event)
        return event

    def add_event(
        self, kind: str, message: str, track_id: int | None = None
    ) -> dict[str, Any]:
        with self._lock:
            return self._push_event_locked(kind, message, track_id)

    def configure_crossing(
        self, *, orientation: str | None = None, position: float | None = None
    ) -> bool:
        with self._lock:
            changed = self.crossing.configure(orientation, position)
            if changed:
                line = (
                    "Horizontal"
                    if self.crossing.orientation == "horizontal"
                    else "Vertical"
                )
                self._push_event_locked(
                    "system",
                    f"Counting line set to {line.lower()} {self.crossing.position:.0%}",
                )
            return changed

    def on_tracker_reset(self) -> None:
        """Tracker IDs restart at 1; keep cumulative stats but forget line sides."""
        with self._lock:
            self.crossing.reset_state()

    # ------------------------------------------------------------------ #
    def update(
        self,
        active_tracks: Iterable[Any],
        *,
        lost_count: int,
        detections_count: int,
        latency_ms: float,
        now: float,
        frame_w: int,
        frame_h: int,
        update_crossing: bool = True,
    ) -> list[dict[str, Any]]:
        """Record one processed frame. `active_tracks` need .id/.cls_name/.bbox."""
        new_events: list[dict[str, Any]] = []
        with self._lock:
            # FPS from processed-frame timestamps (measured, not assumed).
            self._frame_times.append(float(now))
            if len(self._frame_times) >= 2:
                span = self._frame_times[-1] - self._frame_times[0]
                self.fps = (len(self._frame_times) - 1) / span if span > 1e-6 else 0.0
            self._latencies.append(float(latency_ms))
            self.avg_latency_ms = sum(self._latencies) / len(self._latencies)
            self.frames_processed += 1
            self.detections_total += int(detections_count)
            self.elapsed_s = max(0.0, float(now) - self._t0_perf)

            counts: dict[str, int] = {}
            visible = 0
            for tr in active_tracks:
                visible += 1
                counts[tr.cls_name] = counts.get(tr.cls_name, 0) + 1
                # ByteTrack reuses IDs after a tracker reset; `uid` tags them
                # with the tracker epoch so old/new tracks are not conflated.
                uid = getattr(tr, "uid", 0) or tr.id
                if uid not in self.unique_ids:
                    self.unique_ids.add(uid)
                    new_events.append(
                        self._push_event_locked(
                            "track", f"ID {tr.id} · {tr.cls_name} entered", tr.id
                        )
                    )
                if update_crossing and frame_w > 0 and frame_h > 0:
                    cx = (tr.bbox[0] + tr.bbox[2]) * 0.5 / frame_w
                    cy = (tr.bbox[1] + tr.bbox[3]) * 0.5 / frame_h
                    direction = self.crossing.update(uid, cx, cy, now)
                    if direction:
                        new_events.append(
                            self._push_event_locked(
                                "cross",
                                f"ID {tr.id} ({tr.cls_name}) crossed {direction}",
                                tr.id,
                            )
                        )
            self.visible_count = visible
            self.lost_count = int(lost_count)
            self.class_counts = counts

            if (
                self._last_sample is None
                or (self.elapsed_s - self._last_sample) >= self.sample_interval_s
            ):
                self._last_sample = self.elapsed_s
                self._history.append((round(self.elapsed_s, 2), visible))
                self._sample_seq += 1
        return new_events

    # ------------------------------------------------------------------ #
    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "fps": self.fps,
                "avg_latency_ms": self.avg_latency_ms,
                "visible": self.visible_count,
                "lost": self.lost_count,
                "detections_total": self.detections_total,
                "unique_tracks": len(self.unique_ids),
                "frames_processed": self.frames_processed,
                "class_counts": dict(self.class_counts),
                "crossing": self.crossing.counts_snapshot(),
                "history": list(self._history),
                "events": [dict(e) for e in list(self._events)[-14:]][::-1],
                "event_seq": self._event_seq,
                "sample_seq": self._sample_seq,
                "elapsed_s": self.elapsed_s,
            }

    def export_snapshot(self) -> dict[str, Any]:
        """Full data for JSON export (summary + complete series + events)."""
        with self._lock:
            return {
                "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                "session_started_at": time.strftime(
                    "%Y-%m-%d %H:%M:%S", time.localtime(self._t0_epoch)
                ),
                "elapsed_s": round(self.elapsed_s, 2),
                "fps": round(self.fps, 2),
                "avg_latency_ms": round(self.avg_latency_ms, 2),
                "unique_tracks": len(self.unique_ids),
                "detection_events_total": self.detections_total,
                "frames_processed": self.frames_processed,
                "objects_visible_now": self.visible_count,
                "objects_recently_lost": self.lost_count,
                "objects_by_class_now": dict(self.class_counts),
                "line_crossing": self.crossing.counts_snapshot(),
                "history": [
                    {"elapsed_s": t, "objects_visible": v} for t, v in self._history
                ],
                "events": [dict(e) for e in self._events],
                "notes": [
                    "Objects now = tracked objects detected in the latest processed frame.",
                    "Unique tracks = distinct track IDs seen this session; IDs come from ByteTrack.",
                    "Detection events = sum of detected boxes across processed frames.",
                    "Motion speeds are image-plane px/s, not calibrated real-world units.",
                ],
            }
