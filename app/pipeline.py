"""Real-time pipeline: capture thread → inference/tracking thread → UI frames.

Threading model
---------------
* Capture thread: owns the camera / video handle; reads frames and writes only
  the latest raw frame into a single-slot mailbox (obsolete frames dropped).
* Processing thread: runs YOLO11 + ByteTrack (under `_infer_lock`), updates
  tracking/trails/analytics/recording, renders the annotated frame and
  publishes it to a latest-frame slot. The UI polls/paints that slot; it never
  waits on capture or inference.
* UI thread: sends commands (start/stop/pause/resume/apply config/...).
  Signals are queued to the UI thread by Qt.

All mutable shared state is guarded by `_lock`; `_infer_lock` serialises
access to the model/tracker so a live stats reset cannot race inference.
"""

from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal

from .analytics import SessionAnalytics
from .config import AppConfig, source_label
from .detector import Detector, DetectorError
from .recorder import RecorderError, VideoRecorder, save_snapshot
from .renderer import HudInfo, RenderOptions, render_frame
from .sources import FrameSource, SourceEnded, SourceError, create_source
from .tracking import TrackManager, TrailStore

log = logging.getLogger("visiontrack.pipeline")

STATE_IDLE = "idle"
STATE_STARTING = "starting"
STATE_RUNNING = "running"
STATE_PAUSED = "paused"
STATE_ERROR = "error"
STATE_ENDED = "ended"


class _Session:
    """Per-run state shared by the capture and processing threads."""

    __slots__ = (
        "cfg",
        "stop",
        "pause",
        "cond",
        "raw_frame",
        "raw_seq",
        "had_reconnect",
    )

    def __init__(self, cfg: AppConfig):
        self.cfg = cfg
        self.stop = threading.Event()
        self.pause = threading.Event()
        self.cond = threading.Condition()
        self.raw_frame: np.ndarray | None = None
        self.raw_seq = 0
        self.had_reconnect = False


def _source_key(cfg: AppConfig) -> tuple:
    return (
        cfg.source_type,
        int(cfg.camera_index),
        cfg.video_path,
        bool(cfg.loop_video),
    )


def _model_key(cfg: AppConfig) -> tuple:
    return (cfg.model_path, cfg.device)


def _detection_key(cfg: AppConfig) -> tuple:
    return (
        int(cfg.imgsz),
        round(float(cfg.conf), 4),
        round(float(cfg.iou), 4),
        tuple(sorted(int(c) for c in cfg.enabled_classes)),
        int(cfg.track_buffer),
    )


class Pipeline(QObject):
    # -- signals (safe to emit from worker threads; Qt queues to the UI) ----
    stateChanged = Signal(str)
    frameAvailable = Signal()
    errorOccurred = Signal(str, str)  # title, message (fatal session errors)
    toast = Signal(str, str)  # level ("info"/"warn"/"error"), message
    recordingChanged = Signal(bool)
    sourceChanged = Signal(dict)

    def __init__(self, config: AppConfig, parent: QObject | None = None):
        super().__init__(parent)
        self._cfg = AppConfig.from_dict(config.to_dict())
        self._lock = threading.RLock()
        self._infer_lock = threading.Lock()

        self._detector = Detector()
        self._tracker = TrackManager(
            forget_timeout_s=self._cfg.forget_timeout_s,
            motion_threshold=self._cfg.motion_threshold,
        )
        self._trails = TrailStore(
            max_points=self._cfg.trail_points, max_age_s=self._cfg.trail_seconds
        )
        self._analytics = SessionAnalytics()
        self._analytics.crossing.orientation = self._cfg.line_orientation
        self._analytics.crossing.position = self._cfg.line_position
        self._analytics.reset(message=None)
        self._recorder = VideoRecorder()
        self._render_options = RenderOptions.from_config(self._cfg)

        self._state = STATE_IDLE
        self._session: _Session | None = None
        self._threads: list[threading.Thread] = []
        self._display: dict | None = None
        self._frame_seq = 0
        self._last_error: tuple[str, str] | None = None
        self._source_info: dict = {}

        self._epoch = 0
        self._state_generation = 0
        self._pending_snapshot = threading.Event()

        # Recording state (guarded by _lock)
        self._rec_armed = False
        self._rec_pending: list[tuple[np.ndarray, float]] = []
        self._rec_armed_at = 0.0

        # One-shot runtime defaults so source selection works offline.
        log.info(
            "Pipeline created (model=%s, device=%s, source=%s)",
            self._cfg.model_path,
            self._cfg.device,
            source_label(self._cfg),
        )

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #
    @property
    def state(self) -> str:
        return self._state

    @property
    def config(self) -> AppConfig:
        return self._cfg

    @property
    def detector(self) -> Detector:
        return self._detector

    @property
    def analytics(self) -> SessionAnalytics:
        return self._analytics

    @property
    def last_error(self) -> tuple[str, str] | None:
        return self._last_error

    @property
    def render_options(self) -> RenderOptions:
        return self._render_options

    def source_info(self) -> dict:
        with self._lock:
            return dict(self._source_info)

    @property
    def is_active(self) -> bool:
        return self._state in (STATE_STARTING, STATE_RUNNING, STATE_PAUSED)

    @property
    def recording_active(self) -> bool:
        with self._lock:
            return self._rec_armed or self._recorder.active

    def latest_display(self) -> dict | None:
        """Latest published frame bundle (annotated, raw, seq, w, h) or None."""
        with self._lock:
            return dict(self._display) if self._display is not None else None

    def stats_snapshot(self) -> dict:
        return self._analytics.snapshot()

    def export_snapshot(self) -> dict:
        return self._analytics.export_snapshot()

    # ------------------------------------------------------------------ #
    # Session lifecycle
    # ------------------------------------------------------------------ #
    def start(self) -> bool:
        """Start (or restart) detection with the current configuration."""
        if self._state in (STATE_STARTING, STATE_RUNNING, STATE_PAUSED):
            return False
        self.stop()  # join any leftover threads from an error/ended session
        cfg = self._cfg
        with self._lock:
            self._last_error = None
            self._source_info = {}
            self._display = None
            self._pending_snapshot.clear()
            self._rec_armed = False
            self._rec_pending = []

            # Fresh session stats & tracker generation.
            self._analytics.crossing.orientation = cfg.line_orientation
            self._analytics.crossing.position = cfg.line_position
            self._analytics.reset(message="Session started")
            self._epoch += 1
            self._state_generation += 1
            self._tracker.set_epoch(self._epoch)
            self._tracker.configure(
                forget_timeout_s=cfg.forget_timeout_s,
                motion_threshold=cfg.motion_threshold,
            )
            self._tracker.clear()
            self._trails.configure(
                max_points=cfg.trail_points, max_age_s=cfg.trail_seconds
            )
            self._trails.clear()
            self._render_options = RenderOptions.from_config(cfg)
            self._detector.reset_tracker()

            session = _Session(cfg.copy())
            self._session = session
            self._state = STATE_STARTING
            capture = threading.Thread(
                target=self._capture_loop,
                args=(session,),
                name="VT-Capture",
                daemon=True,
            )
            process = threading.Thread(
                target=self._processing_loop,
                args=(session,),
                name="VT-Process",
                daemon=True,
            )
            self._threads = [capture, process]
        log.info(
            "Starting session: source=%s model=%s device=%s imgsz=%d conf=%.2f iou=%.2f",
            source_label(cfg),
            cfg.model_path,
            cfg.device,
            cfg.imgsz,
            cfg.conf,
            cfg.iou,
        )
        self.stateChanged.emit(STATE_STARTING)
        capture.start()
        process.start()
        return True

    def stop(self) -> None:
        """Stop capture/inference, finalise recording and release all resources."""
        with self._lock:
            session = self._session
            self._session = None
            threads = list(self._threads)
            self._threads = []
            was_state = self._state
        if session is not None:
            session.stop.set()
            with session.cond:
                session.pause.clear()
                session.cond.notify_all()
        for thread in threads:
            if thread is not threading.current_thread():
                thread.join(timeout=4.0)
                if thread.is_alive():
                    log.warning("Thread %s did not exit within timeout", thread.name)

        # Finalise a recording that is still open (normally done by the worker).
        rec_notes: list[tuple[str, str]] = []
        with self._lock:
            was_rec = self._rec_armed or self._recorder.active
            if was_rec:
                path, err, frames = self._finalize_recording_locked()
                if path is not None:
                    rec_notes.append(
                        ("info", f"Recording saved · {path.name} ({frames} frames)")
                    )
                elif err:
                    rec_notes.append(("error", f"Recording failed: {err}"))
            if self._state in (STATE_STARTING, STATE_RUNNING, STATE_PAUSED):
                self._state = STATE_IDLE
                new_state = STATE_IDLE
            else:
                new_state = None
        if was_rec:
            self.recordingChanged.emit(False)
        for level, msg in rec_notes:
            self.toast.emit(level, msg)
        if new_state is not None:
            log.info("Session stopped (state=idle)")
            self.stateChanged.emit(new_state)

    def pause(self) -> bool:
        with self._lock:
            session = self._session
            if session is None or self._state != STATE_RUNNING:
                return False
            with session.cond:
                session.pause.set()
                session.cond.notify_all()
            self._state = STATE_PAUSED
        log.info("Session paused")
        self.stateChanged.emit(STATE_PAUSED)
        return True

    def resume(self) -> bool:
        with self._lock:
            session = self._session
            if session is None or self._state != STATE_PAUSED:
                return False
            with session.cond:
                session.pause.clear()
                session.cond.notify_all()
            self._state = STATE_RUNNING
        log.info("Session resumed")
        self.stateChanged.emit(STATE_RUNNING)
        return True

    def toggle_pause(self) -> None:
        if self._state == STATE_RUNNING:
            self.pause()
        elif self._state == STATE_PAUSED:
            self.resume()

    def shutdown(self) -> None:
        """Called when the application window closes."""
        log.info("Shutting down pipeline")
        self.stop()

    # ------------------------------------------------------------------ #
    # Configuration changes
    # ------------------------------------------------------------------ #
    def apply_config(
        self, new_config: AppConfig, *, force_restart: bool = False
    ) -> bool:
        """Apply a new configuration. Returns True if the session was restarted.

        * Source / model / device changes restart the running session.
        * Detection parameter changes hot-apply and reset tracking (new IDs)
          without losing cumulative analytics.
        * Display / tracking / line settings hot-apply immediately.
        """
        new_cfg = AppConfig.from_dict(new_config.to_dict())
        with self._lock:
            old_cfg = self._cfg
            self._cfg = new_cfg
            self._render_options = RenderOptions.from_config(new_cfg)
            state = self._state

        source_changed = _source_key(old_cfg) != _source_key(new_cfg)
        model_changed = _model_key(old_cfg) != _model_key(new_cfg)
        detection_changed = _detection_key(old_cfg) != _detection_key(new_cfg)
        needs_restart = force_restart or source_changed or model_changed

        if needs_restart and state in (
            STATE_STARTING,
            STATE_RUNNING,
            STATE_PAUSED,
            STATE_ERROR,
            STATE_ENDED,
        ):
            log.info(
                "Restarting session (source/model changed): source=%s model=%s",
                source_label(new_cfg),
                new_cfg.model_path,
            )
            self.stop()
            return self.start()

        if detection_changed and state in (STATE_RUNNING, STATE_PAUSED):
            # Reset ByteTrack + overlay state under the inference lock so the
            # worker cannot be mid-inference while its model predictor changes.
            with self._infer_lock:
                with self._lock:
                    self._reset_tracking_state_locked()
            log.info("Detection parameters changed; tracker reset")
            self.toast.emit("info", "Detection settings applied — tracking restarted")

        with self._lock:
            self._tracker.configure(
                forget_timeout_s=new_cfg.forget_timeout_s,
                motion_threshold=new_cfg.motion_threshold,
            )
            self._trails.configure(
                max_points=new_cfg.trail_points, max_age_s=new_cfg.trail_seconds
            )
            # Counting line geometry (resets crossing counts only when moved/rotated).
            crossing = self._analytics.crossing
            if (
                crossing.orientation != new_cfg.line_orientation
                or abs(crossing.position - new_cfg.line_position) > 1e-6
            ):
                self._analytics.configure_crossing(
                    orientation=new_cfg.line_orientation, position=new_cfg.line_position
                )
        return False

    def _reset_tracking_state_locked(self) -> None:
        """Caller must hold `_infer_lock` and `_lock`."""
        self._state_generation += 1
        self._epoch += 1
        self._detector.reset_tracker()
        self._tracker.set_epoch(self._epoch)
        self._tracker.clear()
        self._trails.clear()
        self._analytics.on_tracker_reset()

    def reset_session_stats(self) -> bool:
        """Zero analytics + tracker state mid-session (session keeps running)."""
        with self._lock:
            if self._state not in (STATE_RUNNING, STATE_PAUSED):
                return False
        with self._infer_lock:
            with self._lock:
                self._reset_tracking_state_locked()
                self._analytics.reset(message="Session stats reset")
        log.info("Session statistics reset by user")
        self.toast.emit("info", "Session statistics reset")
        return True

    # ------------------------------------------------------------------ #
    # Snapshots & recording
    # ------------------------------------------------------------------ #
    def request_snapshot(self) -> None:
        with self._lock:
            state = self._state
            display = dict(self._display) if self._display is not None else None
        if state in (STATE_RUNNING, STATE_STARTING):
            # Saved by the processing thread right after the next frame render.
            self._pending_snapshot.set()
            return
        if display is not None and display.get("annotated") is not None:
            try:
                path = save_snapshot(display["annotated"])
            except RecorderError as exc:
                log.warning("Snapshot failed: %s", exc)
                self.toast.emit("error", str(exc))
            else:
                self.toast.emit("info", f"Snapshot saved · {path.name}")
            return
        self.toast.emit("warn", "Nothing to capture yet — start detection first.")

    def set_recording(self, want: bool) -> bool:
        """Start/stop annotated recording. Only one recording can be active."""
        if want:
            with self._lock:
                if self._state not in (STATE_RUNNING, STATE_PAUSED):
                    self.toast.emit("warn", "Start detection before recording.")
                    return False
                if self._recorder.active or self._rec_armed:
                    return False
                self._rec_armed = True
                self._rec_pending = []
                self._rec_armed_at = time.perf_counter()
            log.info("Recording requested (buffering first frames to measure FPS)")
            self.recordingChanged.emit(True)
            self.toast.emit("info", "Recording started — measuring frame rate")
            return True

        with self._lock:
            was_recording = self._rec_armed or self._recorder.active
            if not was_recording:
                return False
            path, err, frames = self._finalize_recording_locked()
            duration = self._recorder.duration_s if path is not None else 0.0
        if not was_recording:
            return False
        log.info(
            "Recording stopped by user: path=%s frames=%d err=%s", path, frames, err
        )
        self.recordingChanged.emit(False)
        if err:
            self.toast.emit("error", f"Recording failed: {err}")
        elif path is not None:
            self.toast.emit("info", f"Recording saved · {path.name} ({frames} frames)")
        else:
            self.toast.emit("warn", "Recording cancelled — no frames were captured")
        return True

    def _should_open_writer_locked(self, now: float) -> bool:
        pending = self._rec_pending
        n = len(pending)
        if n >= 8:
            return True
        if n >= 2 and (pending[-1][1] - pending[0][1]) >= 0.45:
            return True
        if n >= 2 and (now - self._rec_armed_at) > 1.2:
            return True
        return False

    def _open_writer_from_pending_locked(self) -> None:
        pending = self._rec_pending
        if not pending:
            raise RecorderError("No frames were buffered for recording.")
        if len(pending) >= 2:
            span = pending[-1][1] - pending[0][1]
            fps = (len(pending) - 1) / span if span > 1e-3 else 12.0
            fps = max(4.0, min(30.0, fps))
        else:
            fps = 12.0
        self._recorder.start(pending[0][0], fps)
        for frame, _ in pending[1:]:
            self._recorder.write(frame)
        self._rec_pending.clear()
        self._rec_armed = False

    def _finalize_recording_locked(self) -> tuple[Path | None, str | None, int]:
        """Start the writer if still armed with buffered frames, then stop it."""
        err: str | None = None
        if self._rec_armed:
            if self._rec_pending:
                try:
                    self._open_writer_from_pending_locked()
                except RecorderError as exc:
                    err = str(exc)
                    self._rec_armed = False
                    self._rec_pending.clear()
            else:
                self._rec_armed = False
                return None, err, 0
        if not self._recorder.active:
            return None, err, 0
        frames = self._recorder.frames_written
        path = self._recorder.stop()
        return path, err, frames

    # ------------------------------------------------------------------ #
    # Worker threads
    # ------------------------------------------------------------------ #
    @staticmethod
    def _wait_if_paused(session: _Session) -> None:
        with session.cond:
            while session.pause.is_set() and not session.stop.is_set():
                session.cond.wait(timeout=0.1)

    def _capture_loop(self, session: _Session) -> None:
        cfg = session.cfg
        source: FrameSource | None = None
        opened = False
        failures = 0
        try:
            while not session.stop.is_set():
                self._wait_if_paused(session)
                if session.stop.is_set():
                    break
                if not opened:
                    try:
                        source = create_source(
                            cfg.source_type,
                            camera_index=cfg.camera_index,
                            video_path=cfg.video_path,
                            loop=cfg.loop_video,
                        )
                        source.open()
                    except SourceError as exc:
                        source = None
                        if (
                            cfg.source_type == "camera"
                            and failures < 2
                            and not session.stop.is_set()
                        ):
                            failures += 1
                            log.warning(
                                "Camera open failed (attempt %d/3): %s", failures, exc
                            )
                            session.stop.wait(0.8)
                            continue
                        self._fail_session(
                            session,
                            "Camera unavailable"
                            if cfg.source_type == "camera"
                            else "Video unavailable",
                            str(exc),
                        )
                        return
                    except Exception as exc:  # pragma: no cover - defensive
                        log.exception("Unexpected error opening source")
                        self._fail_session(
                            session,
                            "Source error",
                            f"Unexpected error while opening the source: {exc}",
                        )
                        return
                    opened = True
                    name = getattr(source, "camera_name", None) or (
                        Path(cfg.video_path).name
                        if cfg.source_type == "video"
                        else f"Camera {cfg.camera_index}"
                    )
                    info = {
                        "kind": source.kind,
                        "name": name,
                        "label": name,
                        "width": int(source.width),
                        "height": int(source.height),
                        "fps": float(source.native_fps),
                    }
                    with self._lock:
                        if self._session is session:
                            self._source_info = info
                    log.info(
                        "Source opened: %s %dx%d @ %.1f fps",
                        name,
                        source.width,
                        source.height,
                        source.native_fps,
                    )
                    self.sourceChanged.emit(dict(info))
                    if session.had_reconnect:
                        session.had_reconnect = False
                        self.toast.emit("info", "Camera reconnected")
                    failures = 0
                try:
                    frame = source.read()
                except SourceEnded as exc:
                    self._ended_session(session, str(exc))
                    return
                except SourceError as exc:
                    if (
                        cfg.source_type == "camera"
                        and failures < 2
                        and not session.stop.is_set()
                    ):
                        failures += 1
                        session.had_reconnect = True
                        log.warning(
                            "Camera read failed (%s); reconnecting (attempt %d/2)",
                            exc,
                            failures,
                        )
                        try:
                            source.close()
                        except Exception:
                            pass
                        source = None
                        opened = False
                        session.stop.wait(0.6)
                        continue
                    self._fail_session(
                        session,
                        "Camera disconnected"
                        if cfg.source_type == "camera"
                        else "Playback error",
                        str(exc),
                    )
                    return
                except Exception as exc:  # pragma: no cover - defensive
                    log.exception("Unexpected capture error")
                    self._fail_session(
                        session,
                        "Capture error",
                        f"Unexpected error while reading frames: {exc}",
                    )
                    return
                with session.cond:
                    if session.stop.is_set():
                        break
                    session.raw_frame = (
                        frame  # single-slot mailbox: overwrite stale frames
                    )
                    session.raw_seq += 1
                    session.cond.notify_all()
        finally:
            if source is not None:
                try:
                    source.close()
                except Exception:  # pragma: no cover
                    pass

    def _processing_loop(self, session: _Session) -> None:
        detector = self._detector
        detector_ready = False
        next_allowed = 0.0
        rec_notes: list[tuple[str, str]] = []
        exited_cleanly = False
        try:
            while not session.stop.is_set():
                cfg = self._cfg

                # ---- target-FPS limit (frame skipping) -------------------
                if cfg.target_fps and cfg.target_fps > 0:
                    while not session.stop.is_set() and not session.pause.is_set():
                        remaining = next_allowed - time.perf_counter()
                        if remaining <= 0:
                            break
                        with session.cond:
                            session.cond.wait(timeout=min(remaining, 0.05))

                # ---- take the newest raw frame (wait while paused/empty) --
                with session.cond:
                    while not session.stop.is_set():
                        if session.pause.is_set():
                            session.cond.wait(timeout=0.1)
                            continue
                        if session.raw_frame is not None:
                            break
                        session.cond.wait(timeout=0.05)
                    if session.stop.is_set():
                        break
                    frame = session.raw_frame
                    session.raw_frame = None
                if (
                    frame is None
                    or not isinstance(frame, np.ndarray)
                    or frame.size == 0
                ):
                    continue

                height, width = frame.shape[:2]

                # ---- inference + tracking (serialised by _infer_lock) -----
                started = time.perf_counter()
                try:
                    with self._infer_lock:
                        with self._lock:
                            generation = self._state_generation
                        if not detector_ready:
                            detector.ensure_loaded(cfg.model_path, cfg.device)
                            detector.reset_tracker()
                            detector_ready = True
                            with self._lock:
                                self._analytics.add_event(
                                    "system",
                                    f"Model ready · {detector.label} on {detector.device.upper()}",
                                )
                        detections = detector.infer(
                            frame,
                            conf=cfg.conf,
                            iou=cfg.iou,
                            imgsz=cfg.imgsz,
                            classes=cfg.enabled_classes,
                            track_buffer=cfg.track_buffer,
                        )
                except DetectorError as exc:
                    self._fail_session(
                        session,
                        "Model error" if not detector_ready else "Detection failed",
                        str(exc),
                    )
                    return
                except Exception as exc:  # pragma: no cover - defensive
                    log.exception("Unexpected inference error")
                    self._fail_session(
                        session,
                        "Detection failed",
                        f"Unexpected detection error: {exc}",
                    )
                    return
                latency_ms = (time.perf_counter() - started) * 1000.0
                now = time.perf_counter()

                if cfg.target_fps and cfg.target_fps > 0:
                    next_allowed = started + 1.0 / max(float(cfg.target_fps), 1.0)

                # ---- state update + render (skip if reset happened mid-flight)
                became_running = False
                rec_changed: bool | None = None
                overlay_notes: list[tuple[str, str]] = []
                rendered = False
                with self._lock:
                    if (
                        self._state_generation != generation
                        or self._session is not session
                    ):
                        continue
                    cfg = self._cfg
                    tracker = self._tracker
                    trails = self._trails
                    analytics = self._analytics

                    tracker.configure(
                        forget_timeout_s=cfg.forget_timeout_s,
                        motion_threshold=cfg.motion_threshold,
                    )
                    trails.configure(
                        max_points=cfg.trail_points, max_age_s=cfg.trail_seconds
                    )
                    tracker.update(detections, now)
                    active = tracker.visible_tracks()
                    for tr in active:
                        cx, cy = tr.center
                        trails.add(tr.id, cx, cy, now)
                    trails.prune(now, keep_ids={t.id for t in tracker.all_tracks()})
                    trail_snapshot = trails.snapshot(now)

                    analytics.update(
                        active,
                        lost_count=tracker.lost_count,
                        detections_count=len(detections),
                        latency_ms=latency_ms,
                        now=now,
                        frame_w=width,
                        frame_h=height,
                        update_crossing=cfg.line_enabled,
                    )
                    fps_display = analytics.fps
                    crossing_view = analytics.crossing if cfg.line_enabled else None
                    options = self._render_options
                    rec_badge = self._rec_armed or self._recorder.active
                    rec_elapsed = (
                        self._recorder.duration_s
                        if self._recorder.active
                        else (len(self._rec_pending) / 12.0 if self._rec_armed else 0.0)
                    )
                    if self._state == STATE_STARTING:
                        self._state = STATE_RUNNING
                        became_running = True
                hud = HudInfo(
                    fps=fps_display,
                    latency_ms=latency_ms,
                    recording=rec_badge,
                    recording_elapsed_s=rec_elapsed,
                )
                annotated = render_frame(
                    frame,
                    active,
                    trail_snapshot,
                    options,
                    crossing=crossing_view,
                    hud=hud,
                    now=now,
                )

                # ---- recording, snapshot, publish (short lock) ------------
                with self._lock:
                    if (
                        self._state_generation != generation
                        or self._session is not session
                    ):
                        continue
                    if self._rec_armed:
                        self._rec_pending.append((annotated, now))
                        if self._should_open_writer_locked(now):
                            try:
                                self._open_writer_from_pending_locked()
                            except RecorderError as exc:
                                log.error("Recording failed to start: %s", exc)
                                self._rec_armed = False
                                self._rec_pending.clear()
                                overlay_notes.append(
                                    ("error", f"Recording failed: {exc}")
                                )
                                rec_changed = False
                            else:
                                overlay_notes.append(
                                    (
                                        "info",
                                        f"Recording file · {self._recorder.path.name}",
                                    )
                                )
                    elif self._recorder.active:
                        try:
                            self._recorder.write(annotated)
                        except Exception as exc:  # pragma: no cover - defensive
                            log.exception("Recording write failed")
                            path, err, _ = self._finalize_recording_locked()
                            overlay_notes.append(
                                ("error", f"Recording stopped after an error: {exc}")
                            )
                            rec_changed = False
                    if self._pending_snapshot.is_set():
                        self._pending_snapshot.clear()
                        try:
                            snap_path = save_snapshot(annotated)
                        except RecorderError as exc:
                            overlay_notes.append(("error", str(exc)))
                        else:
                            overlay_notes.append(
                                ("info", f"Snapshot saved · {snap_path.name}")
                            )
                    self._frame_seq += 1
                    self._display = {
                        "annotated": annotated,
                        "raw": frame,
                        "seq": self._frame_seq,
                        "width": int(width),
                        "height": int(height),
                    }
                rendered = True

                if rec_changed is not None:
                    self.recordingChanged.emit(rec_changed)
                for level, msg in overlay_notes:
                    self.toast.emit(level, msg)
                if became_running:
                    log.info("Session running")
                    self.stateChanged.emit(STATE_RUNNING)
                self.frameAvailable.emit()
            exited_cleanly = True
        except Exception as exc:  # pragma: no cover - last-resort safety net
            log.exception("Fatal processing loop error")
            self._fail_session(
                session,
                "Processing error",
                f"The processing pipeline stopped unexpectedly: {exc}",
            )
        finally:
            # Finalise any active recording when the session ends.
            with self._lock:
                had_rec = self._rec_armed or self._recorder.active
                rec_path = None
                rec_err = None
                rec_frames = 0
                if had_rec:
                    try:
                        rec_path, rec_err, rec_frames = (
                            self._finalize_recording_locked()
                        )
                    except Exception as exc:  # pragma: no cover - defensive
                        log.exception("Failed to finalise recording")
                        rec_err = str(exc)
                self._pending_snapshot.clear()
            if had_rec:
                log.info(
                    "Recording finalised on session end: path=%s frames=%d err=%s",
                    rec_path,
                    rec_frames,
                    rec_err,
                )
                self.recordingChanged.emit(False)
                if rec_err:
                    self.toast.emit("error", f"Recording failed: {rec_err}")
                elif rec_path is not None:
                    self.toast.emit(
                        "info",
                        f"Recording saved · {rec_path.name} ({rec_frames} frames)",
                    )
            for note in rec_notes:
                self.toast.emit(*note)
            log.debug("Processing thread finished (clean=%s)", exited_cleanly)

    # ------------------------------------------------------------------ #
    # Failure handling
    # ------------------------------------------------------------------ #
    def _fail_session(self, session: _Session, title: str, message: str) -> None:
        with self._lock:
            if self._session is not session or self._state == STATE_ERROR:
                return
            self._last_error = (title, message)
            self._state = STATE_ERROR
            session.stop.set()
            with session.cond:
                session.pause.clear()
                session.cond.notify_all()
        log.error("%s: %s", title, message.replace("\n", " "))
        self.errorOccurred.emit(title, message)
        self.stateChanged.emit(STATE_ERROR)

    def _ended_session(self, session: _Session, message: str) -> None:
        with self._lock:
            if self._session is not session or self._state in (STATE_ERROR, STATE_IDLE):
                return
            self._last_error = (
                "Video finished",
                "The end of the clip was reached. Press Replay to start it again.",
            )
            self._state = STATE_ENDED
            session.stop.set()
            with session.cond:
                session.pause.clear()
                session.cond.notify_all()
        log.info("Video finished: %s", message)
        self.stateChanged.emit(STATE_ENDED)
