"""Frame sources: webcam / V4L2 camera and local video files.

A source is a small blocking reader (`read()` returns the next BGR frame).
The pipeline runs it in its own capture thread. Video files are paced at
their native FPS and may loop; cameras request 1280x720 MJPG where supported.
"""

from __future__ import annotations

import logging
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import PROJECT_ROOT

log = logging.getLogger("visiontrack.sources")

CAMERA_WIDTH = 1280
CAMERA_HEIGHT = 720
CAMERA_FPS = 30.0
_SYS_VIDEO4LINUX = Path("/sys/class/video4linux")


class SourceError(RuntimeError):
    """Friendly, user-presentable source failure."""


class SourceEnded(SourceError):
    """Video reached its end and looping is disabled."""


@dataclass(frozen=True)
class CameraInfo:
    index: int
    name: str
    path: str


# --------------------------------------------------------------------------- #
# Enumeration helpers
# --------------------------------------------------------------------------- #
def list_cameras(max_index: int = 12) -> list[CameraInfo]:
    """List usable V4L2 cameras, de-duplicating multiple nodes per device."""
    cameras: list[CameraInfo] = []
    if sys.platform.startswith("linux") and _SYS_VIDEO4LINUX.exists():
        seen_devices: set[str] = set()
        nodes: list[tuple[int, Path]] = []
        for entry in _SYS_VIDEO4LINUX.glob("video*"):
            suffix = entry.name[5:]
            if suffix.isdigit():
                nodes.append((int(suffix), _SYS_VIDEO4LINUX / entry.name))
        for index, sys_node in sorted(nodes):
            dev_path = Path(f"/dev/video{index}")
            if not dev_path.exists():
                continue
            try:
                device_key = os.path.realpath(str(sys_node / "device"))
            except OSError:
                device_key = f"node{index}"
            if device_key in seen_devices:
                continue  # e.g. metadata node of the same UVC camera
            seen_devices.add(device_key)
            try:
                name = (
                    (sys_node / "name")
                    .read_text(encoding="utf-8", errors="replace")
                    .strip()
                )
            except OSError:
                name = f"Camera {index}"
            cameras.append(
                CameraInfo(
                    index=index, name=name or f"Camera {index}", path=str(dev_path)
                )
            )
        return cameras

    # Non-Linux fallback: briefly probe indices (kept conservative).
    for index in range(min(max_index, 6)):
        cap = cv2.VideoCapture(index)
        ok, frame = cap.read() if cap.isOpened() else (False, None)
        cap.release()
        if ok and frame is not None:
            cameras.append(
                CameraInfo(index=index, name=f"Camera {index}", path=f"camera:{index}")
            )
    return cameras


def probe_video(path: str | Path) -> dict[str, float | int | str]:
    """Return metadata for a video file or raise SourceError."""
    p = Path(path).expanduser()
    if not p.is_absolute():
        p = PROJECT_ROOT / p
    if not p.exists():
        raise SourceError(
            f"Video file not found: {path}\n"
            "Choose the bundled demo clip or pick another local video file."
        )
    if not p.is_file():
        raise SourceError(f"Not a video file: {path}")
    cap = cv2.VideoCapture(str(p))
    if not cap.isOpened():
        cap.release()
        raise SourceError(
            f"Could not open the video file: {p.name}\nThe codec may be unsupported or the file may be corrupt."
        )
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise SourceError(
                f"Could not read frames from: {p.name}\nThe file may be corrupt or use an unsupported codec."
            )
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not (1.0 <= fps <= 240.0):
            fps = 25.0
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        h, w = frame.shape[:2]
        return {
            "path": str(p),
            "name": p.name,
            "width": int(w),
            "height": int(h),
            "fps": fps,
            "frame_count": max(count, 0),
            "duration_s": (count / fps) if count > 0 else 0.0,
        }
    finally:
        cap.release()


# --------------------------------------------------------------------------- #
# Frame sources
# --------------------------------------------------------------------------- #
class FrameSource:
    """Blocking frame reader with explicit open/close lifecycle."""

    kind: str = "source"

    def __init__(self) -> None:
        self.width = 0
        self.height = 0
        self.native_fps = 0.0
        self.looped = 0

    def open(self) -> None:  # pragma: no cover - interface
        raise NotImplementedError

    def read(self) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def close(self) -> None:
        pass


class CameraSource(FrameSource):
    """Webcam capture with a duplicate-handle guard and friendly errors."""

    kind = "camera"
    # Process-wide registry of cameras currently open through this class.
    _open_devices: set[int] = set()

    def __init__(self, index: int = 0):
        super().__init__()
        self.index = int(index)
        self._cap: cv2.VideoCapture | None = None
        self._failed_reads = 0
        self.camera_name = f"Camera {self.index}"

    def _open_capture(self, use_mjpg: bool) -> cv2.VideoCapture:
        if sys.platform.startswith("linux"):
            cap = cv2.VideoCapture(self.index, cv2.CAP_V4L2)
        else:
            cap = cv2.VideoCapture(self.index)
        if not cap.isOpened():
            cap.release()
            return cap
        if use_mjpg:
            try:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            except Exception:
                pass
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
        try:
            cap.set(
                cv2.CAP_PROP_BUFFERSIZE, 1
            )  # keep latency low on drivers that honour it
        except Exception:
            pass
        return cap

    def open(self) -> None:
        if self.index in CameraSource._open_devices:
            raise SourceError(
                f"Camera {self.index} is already in use by this application.\n"
                "Stop the current session before starting it again."
            )
        # Enrich the display name from sysfs when available.
        info = next((c for c in list_cameras() if c.index == self.index), None)
        if info is not None:
            self.camera_name = info.name

        attempts: list[bool] = [True, False]  # try MJPG first, then driver defaults
        last_error: Exception | None = None
        for use_mjpg in attempts:
            cap = self._open_capture(use_mjpg)
            if not cap.isOpened():
                last_error = last_error or SourceError("could not open device")
                continue
            # Verify frames actually flow (some nodes open but never deliver).
            first = None
            for _ in range(3):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    first = frame
                    break
                time.sleep(0.03)
            if first is None:
                cap.release()
                last_error = SourceError("camera opened but delivered no frames")
                continue
            CameraSource._open_devices.add(self.index)
            self._cap = cap
            self._pending_first = first
            self.height, self.width = first.shape[:2]
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            self.native_fps = fps if 1.0 <= fps <= 120.0 else CAMERA_FPS
            log.info(
                "Camera %d (%s) opened: %dx%d @ %.1f fps",
                self.index,
                self.camera_name,
                self.width,
                self.height,
                self.native_fps,
            )
            return

        raise SourceError(
            f"Camera {self.index} could not be opened or delivered no frames.\n"
            "It may be disconnected, in use by another application, or unavailable in this environment.\n"
            "Start the demo clip instead to explore VisionTrack offline."
        )

    def read(self) -> np.ndarray:
        pending = getattr(self, "_pending_first", None)
        if pending is not None:
            self._pending_first = None
            return pending
        cap = self._cap
        if cap is None:
            raise SourceError("Camera is not open.")
        ok, frame = cap.read()
        if ok and frame is not None and frame.size > 0:
            self._failed_reads = 0
            return frame
        self._failed_reads += 1
        if self._failed_reads <= 2:
            time.sleep(0.03)
            ok, frame = cap.read()
            if ok and frame is not None and frame.size > 0:
                self._failed_reads = 0
                return frame
        raise SourceError(
            f"Camera {self.index} stopped delivering frames (disconnected or taken by another app).\n"
            "Reconnect it and press Start, or switch to the demo clip."
        )

    def close(self) -> None:
        self._pending_first = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:  # pragma: no cover
                pass
            self._cap = None
        CameraSource._open_devices.discard(self.index)


class VideoSource(FrameSource):
    """Local video file reader, paced to its native FPS, with optional loop."""

    kind = "video"

    def __init__(self, path: str | Path, loop: bool = True):
        super().__init__()
        p = Path(path).expanduser()
        self.path = p if p.is_absolute() else (PROJECT_ROOT / p)
        self.loop = bool(loop)
        self._cap: cv2.VideoCapture | None = None
        self._next_time = 0.0
        self._pending_first: np.ndarray | None = None

    def open(self) -> None:
        if not self.path.exists():
            raise SourceError(
                f"Video file not found: {self.path.name}\n"
                "Choose the bundled demo clip or pick another local video file."
            )
        if not self.path.is_file():
            raise SourceError(f"Not a video file: {self.path.name}")
        cap = cv2.VideoCapture(str(self.path))
        if not cap.isOpened():
            cap.release()
            raise SourceError(
                f"Could not open the video: {self.path.name}\n"
                "The codec may be unsupported or the file may be corrupt. Try the bundled demo clip."
            )
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            cap.release()
            raise SourceError(
                f"Could not read frames from: {self.path.name}\nThe file may be corrupt or empty."
            )
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        self.native_fps = fps if 1.0 <= fps <= 240.0 else 25.0
        self.height, self.width = frame.shape[:2]
        self._cap = cap
        self._pending_first = frame
        self._next_time = time.perf_counter()
        log.info(
            "Video %s opened: %dx%d @ %.2f fps (loop=%s)",
            self.path.name,
            self.width,
            self.height,
            self.native_fps,
            self.loop,
        )

    def _rewind(self) -> bool:
        cap = self._cap
        if cap is None:
            return False
        try:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = cap.read()
        except Exception:
            ok, frame = False, None
        if ok and frame is not None and frame.size > 0:
            if self.looped == 0:
                log.info("Video looped: %s", self.path.name)
            self.looped += 1
            self._pending_first = frame
            self._next_time = time.perf_counter()
            return True
        return False

    def read(self) -> np.ndarray:
        cap = self._cap
        if cap is None:
            raise SourceError("Video source is not open.")
        # Pace playback to native FPS; interruptible wait happens in the pipeline
        # because stop is checked between reads and intervals are <= ~0.2 s.
        delay = self._next_time - time.perf_counter()
        if delay > 0:
            time.sleep(min(delay, 0.25))
        frame: np.ndarray | None = None
        if self._pending_first is not None:
            frame = self._pending_first
            self._pending_first = None
        else:
            ok, f = cap.read()
            if ok and f is not None and f.size > 0:
                frame = f
        if frame is None:
            if not self.loop:
                raise SourceEnded("The video has finished playing.")
            if not self._rewind():
                if not self._rewind():  # one retry, then give up clearly
                    raise SourceError(
                        f"Playback of {self.path.name} stopped unexpectedly (corrupt or unsupported file)."
                    )
            frame = self._pending_first
            self._pending_first = None
            if frame is None:
                raise SourceError(f"Playback of {self.path.name} stopped unexpectedly.")
        # Advance the pacing clock, dropping catch-up frames if we fell behind.
        interval = 1.0 / self.native_fps
        now = time.perf_counter()
        self._next_time += interval
        if self._next_time < now - interval:
            self._next_time = now + interval
        return frame

    def close(self) -> None:
        self._pending_first = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:  # pragma: no cover
                pass
            self._cap = None


def create_source(
    kind: str, *, camera_index: int = 0, video_path: str = "", loop: bool = True
) -> FrameSource:
    if kind == "camera":
        return CameraSource(camera_index)
    if kind == "video":
        return VideoSource(video_path, loop=loop)
    raise SourceError(f"Unknown source type: {kind}")
