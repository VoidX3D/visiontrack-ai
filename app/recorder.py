"""Snapshots, annotated video recording and session exports.

Outputs are organised under outputs/:
    snapshots/   annotated JPEG snapshots
    recordings/  annotated MP4 video clips
    exports/     session CSV / JSON exports
    logs/        rotating diagnostics log (see logging_setup)

Recording is guarded so only one recording can be active at a time. Nothing
here deletes files.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from .config import OUTPUT_DIR

log = logging.getLogger("visiontrack.recorder")


class RecorderError(RuntimeError):
    """Friendly snapshot/recording/export failure."""


def ensure_output_dirs(root: Path | None = None) -> dict[str, Path]:
    base = Path(root) if root is not None else OUTPUT_DIR
    dirs = {
        "base": base,
        "snapshots": base / "snapshots",
        "recordings": base / "recordings",
        "exports": base / "exports",
        "logs": base / "logs",
    }
    for path in dirs.values():
        path.mkdir(parents=True, exist_ok=True)
    return dirs


def _timestamp() -> str:
    return time.strftime("%Y%m%d-%H%M%S")


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    for i in range(1, 1000):
        candidate = path.with_name(f"{path.stem}-{i}{path.suffix}")
        if not candidate.exists():
            return candidate
    return path.with_name(f"{path.stem}-{int(time.time() * 1000)}{path.suffix}")


def save_snapshot(
    frame_bgr: np.ndarray | None, root: Path | None = None, prefix: str = "snapshot"
) -> Path:
    """Write an annotated frame as JPEG. Raises RecorderError on failure."""
    if (
        frame_bgr is None
        or not isinstance(frame_bgr, np.ndarray)
        or frame_bgr.size == 0
    ):
        raise RecorderError(
            "No frame is available to capture yet. Start detection first."
        )
    dirs = ensure_output_dirs(root)
    path = _unique_path(dirs["snapshots"] / f"{prefix}_{_timestamp()}.jpg")
    try:
        ok = cv2.imwrite(str(path), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    except Exception as exc:  # pragma: no cover - OpenCV usually returns False
        raise RecorderError(f"Could not save snapshot: {exc}") from exc
    if not ok or not path.exists() or path.stat().st_size == 0:
        raise RecorderError(f"Could not write snapshot to {path}")
    log.info("Snapshot saved: %s", path)
    return path


def save_frame_image(
    frame_bgr: np.ndarray | None, name: str, root: Path | None = None
) -> Path:
    """Save a frame with an explicit filename stem (used by automated UI checks)."""
    if (
        frame_bgr is None
        or not isinstance(frame_bgr, np.ndarray)
        or frame_bgr.size == 0
    ):
        raise RecorderError("No frame is available to capture.")
    dirs = ensure_output_dirs(root)
    path = _unique_path(dirs["snapshots"] / f"{name}.jpg")
    if not cv2.imwrite(str(path), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92]):
        raise RecorderError(f"Could not write image to {path}")
    return path


class VideoRecorder:
    """Single-session annotated video writer (mp4v MP4, with safe fallbacks)."""

    _CODECS = (("mp4v", ".mp4"), ("avc1", ".mp4"), ("MJPG", ".avi"))
    # Process-wide guard: only one recorder may own a video writer at a time.
    _active_owner: "VideoRecorder | None" = None

    def __init__(self, root: Path | None = None):
        self._dirs = ensure_output_dirs(root)
        self._writer: cv2.VideoWriter | None = None
        self._path: Path | None = None
        self._size: tuple[int, int] | None = None
        self._fps: float = 0.0
        self._frames = 0
        self._started_at = 0.0

    @property
    def active(self) -> bool:
        return self._writer is not None

    @property
    def path(self) -> Path | None:
        return self._path

    @property
    def frames_written(self) -> int:
        return self._frames

    @property
    def elapsed_s(self) -> float:
        return max(0.0, time.monotonic() - self._started_at) if self.active else 0.0

    @property
    def duration_s(self) -> float:
        """Video duration represented by the frames written so far (frames / fps)."""
        return (self._frames / self._fps) if self._fps > 0 else 0.0

    @property
    def fps(self) -> float:
        return self._fps

    def start(self, frame_bgr: np.ndarray | None, fps: float = 12.0) -> Path:
        owner = VideoRecorder._active_owner
        if self._writer is not None or (owner is not None and owner is not self):
            raise RecorderError(
                "A recording is already in progress. Stop it before starting another."
            )
        if (
            frame_bgr is None
            or not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.size == 0
        ):
            raise RecorderError("Cannot start recording without a video frame.")
        if frame_bgr.ndim != 3 or frame_bgr.shape[2] != 3:
            raise RecorderError(
                "Cannot start recording: frame is not a 3-channel colour image."
            )
        h, w = frame_bgr.shape[:2]
        fps = float(max(1.0, min(60.0, fps)))
        stamp = _timestamp()
        last_error: Exception | None = None
        for fourcc, ext in self._CODECS:
            path = _unique_path(self._dirs["recordings"] / f"session_{stamp}{ext}")
            writer = None
            try:
                writer = cv2.VideoWriter(
                    str(path), cv2.VideoWriter_fourcc(*fourcc), fps, (int(w), int(h))
                )
                if not writer.isOpened():
                    raise RecorderError(f"codec {fourcc} not available")
                # Verify the writer actually accepts a frame before committing.
                writer.write(frame_bgr)
            except Exception as exc:
                last_error = exc
                if writer is not None:
                    writer.release()
                try:
                    if path.exists():
                        path.unlink()  # only the empty file we just created
                except OSError:
                    pass
                continue
            self._writer = writer
            VideoRecorder._active_owner = self
            self._path = path
            self._size = (int(w), int(h))
            self._fps = fps
            self._frames = 1
            self._started_at = time.monotonic()
            log.info(
                "Recording started: %s (%dx%d @ %.1f fps, %s)", path, w, h, fps, fourcc
            )
            return path
        raise RecorderError(
            f"Could not start video recording on this system ({last_error})."
        )

    def write(self, frame_bgr: np.ndarray) -> bool:
        if self._writer is None or self._size is None:
            return False
        if (
            frame_bgr is None
            or not isinstance(frame_bgr, np.ndarray)
            or frame_bgr.size == 0
        ):
            return False
        if frame_bgr.ndim == 2:
            frame_bgr = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2BGR)
        h, w = frame_bgr.shape[:2]
        if (w, h) != self._size:
            frame_bgr = cv2.resize(frame_bgr, self._size, interpolation=cv2.INTER_AREA)
        if frame_bgr.dtype != np.uint8:
            frame_bgr = np.clip(frame_bgr, 0, 255).astype(np.uint8)
        self._writer.write(np.ascontiguousarray(frame_bgr))
        self._frames += 1
        return True

    def stop(self) -> Path | None:
        path = self._path
        if self._writer is not None:
            try:
                self._writer.release()
            except Exception:  # pragma: no cover
                pass
            log.info(
                "Recording stopped: %s (%d frames, %.1fs)",
                path,
                self._frames,
                self.elapsed_s,
            )
        self._writer = None
        if VideoRecorder._active_owner is self:
            VideoRecorder._active_owner = None
        self._size = None
        self._path = None
        self._fps = 0.0
        if path is not None and path.exists() and path.stat().st_size == 0:
            log.warning("Recording file is empty: %s", path)
        return path


# --------------------------------------------------------------------------- #
# Exports
# --------------------------------------------------------------------------- #
def export_session_json(snapshot: dict[str, Any], root: Path | None = None) -> Path:
    dirs = ensure_output_dirs(root)
    path = _unique_path(dirs["exports"] / f"session_{_timestamp()}.json")
    try:
        path.write_text(
            json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except OSError as exc:
        raise RecorderError(f"Could not write JSON export: {exc}") from exc
    log.info("Session JSON exported: %s", path)
    return path


def export_history_csv(history: Iterable[Any], root: Path | None = None) -> Path:
    """Export the visible-objects time series (elapsed_s, objects_visible).

    Accepts analytics history tuples ``(elapsed_s, objects_visible)`` as well
    as dict rows with the same keys.
    """
    dirs = ensure_output_dirs(root)
    path = _unique_path(dirs["exports"] / f"session_{_timestamp()}.csv")
    try:
        with path.open("w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["elapsed_s", "objects_visible"])
            for row in history:
                if isinstance(row, dict):
                    elapsed = row.get("elapsed_s", "")
                    visible = row.get("objects_visible", "")
                elif isinstance(row, (tuple, list)) and len(row) >= 2:
                    elapsed, visible = row[0], row[1]
                else:
                    continue
                writer.writerow([elapsed, visible])
    except OSError as exc:
        raise RecorderError(f"Could not write CSV export: {exc}") from exc
    log.info("Session CSV exported: %s", path)
    return path
