"""End-to-end pipeline integration tests (real model, bundled demo clip).

Runs headless with QCoreApplication; no GUI or camera needed.
"""

from __future__ import annotations

import os
import tempfile
import threading
import time
import unittest
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QCoreApplication  # noqa: E402

from app.config import EVERYDAY_CLASSES, OUTPUT_DIR, SAMPLE_VIDEO_REL, AppConfig  # noqa: E402
from app.pipeline import (  # noqa: E402
    STATE_ENDED,
    STATE_ERROR,
    STATE_IDLE,
    STATE_PAUSED,
    STATE_RUNNING,
    STATE_STARTING,
    Pipeline,
)

APP = QCoreApplication.instance() or QCoreApplication([])


def wait_until(pred, timeout: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        APP.processEvents()
        if pred():
            return True
        time.sleep(0.02)
    APP.processEvents()
    return bool(pred())


def write_short_clip(path: Path, frames: int = 10, fps: float = 20.0) -> None:
    w, h = 160, 96
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("MJPG writer unavailable")
    for i in range(frames):
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :] = (20 + i * 8, 80, 140)
        cv2.rectangle(img, (10 + i * 6, 20), (50 + i * 6, 80), (240, 240, 240), -1)
        writer.write(img)
    writer.release()


def new_files(directory: Path, before: set[str]) -> list[Path]:
    if not directory.exists():
        return []
    return [p for p in directory.iterdir() if p.is_file() and p.name not in before]


class PipelineHarness:
    """Collects pipeline signals in a thread-safe way."""

    def __init__(self, pipeline: Pipeline):
        self.p = pipeline
        self._lock = threading.Lock()
        self.states: list[str] = []
        self.errors: list[tuple[str, str]] = []
        self.toasts: list[tuple[str, str]] = []
        self.record_states: list[bool] = []
        self.sources: list[dict] = []
        self.frames = 0
        pipeline.stateChanged.connect(self._on_state)
        pipeline.errorOccurred.connect(self._on_error)
        pipeline.toast.connect(self._on_toast)
        pipeline.recordingChanged.connect(self._on_record)
        pipeline.sourceChanged.connect(self._on_source)
        pipeline.frameAvailable.connect(self._on_frame)

    def _on_state(self, s):
        with self._lock:
            self.states.append(s)

    def _on_error(self, title, message):
        with self._lock:
            self.errors.append((title, message))

    def _on_toast(self, level, message):
        with self._lock:
            self.toasts.append((level, message))

    def _on_record(self, on):
        with self._lock:
            self.record_states.append(bool(on))

    def _on_source(self, info):
        with self._lock:
            self.sources.append(dict(info))

    def _on_frame(self):
        with self._lock:
            self.frames += 1

    def has_toast(self, needle: str) -> bool:
        with self._lock:
            return any(needle.lower() in msg.lower() for _, msg in self.toasts)

    def state_list(self) -> list[str]:
        with self._lock:
            return list(self.states)

    def frame_count(self) -> int:
        with self._lock:
            return self.frames

    def error_list(self) -> list[tuple[str, str]]:
        with self._lock:
            return list(self.errors)

    def record_list(self) -> list[bool]:
        with self._lock:
            return list(self.record_states)


def demo_cfg(**overrides) -> AppConfig:
    cfg = AppConfig(
        source_type="video",
        video_path=SAMPLE_VIDEO_REL,
        loop_video=True,
        model_path="yolo11n.pt",
        device="cpu",
        imgsz=320,
        target_fps=0.0,
    )
    for k, v in overrides.items():
        setattr(cfg, k, v)
    return cfg


class PipelineEndToEndTests(unittest.TestCase):
    def test_demo_session_full_cycle(self):
        p = Pipeline(demo_cfg())
        h = PipelineHarness(p)
        self.addCleanup(p.shutdown)
        self.assertEqual(p.state, STATE_IDLE)
        self.assertIsNone(p.latest_display())
        self.assertFalse(p.is_active)

        # ---- start -> running -------------------------------------------
        self.assertTrue(p.start())
        # state is updated just before the signal is emitted from the worker thread
        self.assertTrue(
            wait_until(
                lambda: p.state == STATE_RUNNING and STATE_RUNNING in h.state_list(),
                40.0,
            )
        )
        self.assertTrue(p.is_active)
        self.assertFalse(p.start())  # already running
        self.assertIn(STATE_STARTING, h.state_list())
        self.assertIn(STATE_RUNNING, h.state_list())

        # source metadata emitted
        self.assertTrue(wait_until(lambda: bool(h.sources), 5.0))
        info = p.source_info()
        self.assertEqual(info.get("kind"), "video")
        self.assertEqual(info.get("width"), 768)
        self.assertEqual(info.get("height"), 432)
        self.assertAlmostEqual(info.get("fps", 0.0), 12.0, delta=0.2)

        # wait for a few processed frames
        self.assertTrue(
            wait_until(lambda: p.stats_snapshot()["frames_processed"] >= 4, 25.0)
        )
        self.assertTrue(wait_until(lambda: h.frame_count() >= 3, 5.0))

        disp = p.latest_display()
        self.assertIsNotNone(disp)
        self.assertGreater(disp["seq"], 0)
        self.assertEqual(disp["width"], 768)
        self.assertEqual(disp["height"], 432)
        self.assertEqual(disp["annotated"].shape, (432, 768, 3))
        self.assertEqual(disp["annotated"].dtype, np.uint8)
        self.assertEqual(disp["raw"].shape, (432, 768, 3))

        # the clip starts with a quiet street scene; wait until everyday objects appear
        self.assertTrue(
            wait_until(lambda: p.stats_snapshot()["detections_total"] > 0, 20.0)
        )
        snap = p.stats_snapshot()
        self.assertEqual(
            snap["frames_processed"], p.stats_snapshot()["frames_processed"]
        )
        self.assertGreater(snap["detections_total"], 0)
        self.assertGreater(snap["unique_tracks"], 0)
        self.assertGreater(snap["avg_latency_ms"], 0.0)
        self.assertGreater(snap["fps"], 0.0)
        self.assertIsInstance(snap["class_counts"], dict)
        self.assertTrue(snap["history"])
        self.assertTrue(snap["events"])
        self.assertEqual(snap["events"][-1]["message"], "Session started")
        self.assertTrue(any(e["kind"] == "track" for e in snap["events"]))
        self.assertTrue(any(e["kind"] == "system" for e in snap["events"]))
        exp = p.export_snapshot()
        self.assertIn("history", exp)
        self.assertGreater(exp["frames_processed"], 0)

        # ---- pause / resume ---------------------------------------------
        self.assertTrue(p.pause())
        self.assertEqual(p.state, STATE_PAUSED)
        time.sleep(0.2)
        wait_until(lambda: False, 0.4)  # keep events flowing while paused
        paused_at = p.stats_snapshot()["frames_processed"]
        time.sleep(0.8)
        APP.processEvents()
        self.assertLessEqual(p.stats_snapshot()["frames_processed"], paused_at + 1)
        self.assertFalse(p.pause())  # already paused
        p.toggle_pause()  # resumes
        self.assertEqual(p.state, STATE_RUNNING)
        self.assertTrue(
            wait_until(
                lambda: p.stats_snapshot()["frames_processed"] >= paused_at + 2, 10.0
            )
        )
        self.assertIn(STATE_PAUSED, h.state_list())

        # ---- snapshot ----------------------------------------------------
        snap_dir = OUTPUT_DIR / "snapshots"
        before_snaps = (
            {q.name for q in snap_dir.iterdir()} if snap_dir.exists() else set()
        )
        p.request_snapshot()
        self.assertTrue(
            wait_until(lambda: bool(new_files(snap_dir, before_snaps)), 8.0)
        )
        shot = new_files(snap_dir, before_snaps)[0]
        self.assertGreater(shot.stat().st_size, 1000)
        self.assertIsNotNone(cv2.imread(str(shot)))
        self.assertTrue(wait_until(lambda: h.has_toast("Snapshot saved"), 2.0))

        # ---- recording (start, wait for the writer, stop) ----------------
        rec_dir = OUTPUT_DIR / "recordings"
        before_rec = {q.name for q in rec_dir.iterdir()} if rec_dir.exists() else set()
        self.assertTrue(p.set_recording(True))
        self.assertTrue(p.recording_active)
        self.assertFalse(p.set_recording(True))  # duplicate request ignored
        # writer opens once enough frames are buffered to measure FPS
        self.assertTrue(wait_until(lambda: bool(new_files(rec_dir, before_rec)), 10.0))
        rec_file = new_files(rec_dir, before_rec)[0]
        # let a few frames be written
        wait_until(lambda: False, 1.2)
        self.assertTrue(p.set_recording(False))
        self.assertFalse(p.recording_active)
        self.assertFalse(p.set_recording(False))
        self.assertEqual(h.record_list()[:2], [True, False])
        self.assertGreater(rec_file.stat().st_size, 0)
        cap = cv2.VideoCapture(str(rec_file))
        try:
            self.assertTrue(cap.isOpened())
            ok, frame = cap.read()
            self.assertTrue(ok)
            self.assertIsNotNone(frame)
            self.assertEqual(frame.shape, (432, 768, 3))
        finally:
            cap.release()
        self.assertTrue(h.has_toast("Recording saved"))

        # ---- reset session stats mid-run ---------------------------------
        self.assertTrue(p.reset_session_stats())
        after_reset = p.stats_snapshot()
        self.assertLessEqual(after_reset["unique_tracks"], 3)  # fresh tracker epoch
        self.assertTrue(
            any(e["message"] == "Session stats reset" for e in after_reset["events"])
        )
        self.assertTrue(h.has_toast("Session statistics reset"))
        reset_frames = after_reset["frames_processed"]
        self.assertTrue(
            wait_until(
                lambda: p.stats_snapshot()["frames_processed"] >= reset_frames + 2, 8.0
            )
        )
        # ---- apply detection change (hot reset, no restart) --------------
        cfg2 = p.config.copy()
        cfg2.conf = 0.42
        cfg2.trail_points = 24
        states_before = len(h.state_list())
        self.assertFalse(p.apply_config(cfg2))
        self.assertEqual(p.state, STATE_RUNNING)
        self.assertEqual(len(h.state_list()), states_before)  # state unchanged
        self.assertTrue(wait_until(lambda: h.has_toast("tracking restarted"), 5.0))
        frames_now = p.stats_snapshot()["frames_processed"]
        self.assertTrue(
            wait_until(
                lambda: p.stats_snapshot()["frames_processed"] >= frames_now + 2, 8.0
            )
        )

        # ---- apply display / tracking / line change (pure hot update) ----
        cfg3 = p.config.copy()
        cfg3.line_orientation = "vertical"
        cfg3.line_position = 0.5
        cfg3.show_trails = False
        cfg3.trail_points = 16
        cfg3.motion_threshold = 20.0
        self.assertFalse(p.apply_config(cfg3))
        self.assertEqual(p.state, STATE_RUNNING)
        self.assertEqual(p.config.line_orientation, "vertical")
        self.assertEqual(p.analytics.crossing.orientation, "vertical")
        self.assertAlmostEqual(p.analytics.crossing.position, 0.5)
        self.assertFalse(p.render_options.show_trails)
        self.assertEqual(h.error_list(), [])

        # ---- stop -> idle, resources released ----------------------------
        p.stop()
        self.assertEqual(p.state, STATE_IDLE)
        self.assertFalse(p.is_active)
        self.assertFalse(p.recording_active)
        self.assertEqual(h.state_list()[-1], STATE_IDLE)
        # stop is idempotent
        p.stop()
        self.assertEqual(p.state, STATE_IDLE)
        # can be started again after stop
        self.assertTrue(p.start())
        self.assertTrue(wait_until(lambda: p.state == STATE_RUNNING, 30.0))
        p.stop()
        self.assertEqual(p.state, STATE_IDLE)

    def test_missing_video_error_recovery_ended_and_restart(self):
        missing = "definitely_missing_video_e2e.mp4"
        p = Pipeline(demo_cfg(video_path=missing))
        h = PipelineHarness(p)
        self.addCleanup(p.shutdown)

        self.assertTrue(p.start())
        self.assertTrue(wait_until(lambda: p.state == STATE_ERROR, 15.0))
        self.assertIsNotNone(p.last_error)
        title, message = p.last_error
        self.assertEqual(title, "Video unavailable")
        self.assertIn("Video file not found", message)
        self.assertIn(missing, message)
        self.assertIn("demo clip", message.lower())
        self.assertEqual(len(h.error_list()), 1)
        self.assertEqual(h.error_list()[0][0], "Video unavailable")
        self.assertIsNone(p.latest_display())
        # ERROR state is sticky across stop()
        p.stop()
        self.assertEqual(p.state, STATE_ERROR)

        # ---- recover by applying the valid demo clip config --------------
        self.assertTrue(p.apply_config(demo_cfg()))
        self.assertTrue(wait_until(lambda: p.state == STATE_RUNNING, 40.0))
        self.assertIsNone(p.last_error)
        self.assertTrue(
            wait_until(lambda: p.stats_snapshot()["frames_processed"] >= 2, 20.0)
        )

        # ---- non-looping short clip ends with STATE_ENDED ----------------
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "short_clip.avi"
            write_short_clip(clip, frames=10, fps=20.0)
            cfg_end = p.config.copy()
            cfg_end.source_type = "video"
            cfg_end.video_path = str(clip)
            cfg_end.loop_video = False
            self.assertTrue(p.apply_config(cfg_end))  # source changed -> restart
            self.assertTrue(wait_until(lambda: p.state == STATE_ENDED, 20.0))
            self.assertEqual(p.last_error is not None, True)
            self.assertEqual(p.last_error[0], "Video finished")
            self.assertIn("Replay", p.last_error[1])
            ended_frames = p.stats_snapshot()["frames_processed"]
            self.assertGreaterEqual(ended_frames, 1)
            # the in-flight frame finishes publishing just after the ENDED signal
            self.assertTrue(wait_until(lambda: p.latest_display() is not None, 3.0))
            # ended state survives stop(); replay via start() works
            p.stop()
            self.assertEqual(p.state, STATE_ENDED)

            # switching back to the looping demo from ENDED auto-restarts
            self.assertTrue(p.apply_config(demo_cfg()))
            self.assertTrue(wait_until(lambda: p.state == STATE_RUNNING, 30.0))
            self.assertIsNone(p.last_error)
            self.assertTrue(
                wait_until(lambda: p.stats_snapshot()["frames_processed"] >= 2, 15.0)
            )
            p.stop()
            self.assertEqual(p.state, STATE_IDLE)

    def test_recording_requires_running_session(self):
        p = Pipeline(demo_cfg())
        self.addCleanup(p.shutdown)
        self.assertFalse(p.set_recording(True))
        self.assertFalse(p.recording_active)
        self.assertFalse(p.reset_session_stats())
        # snapshot without any frame -> friendly warning, no file written
        snap_dir = OUTPUT_DIR / "snapshots"
        before = {q.name for q in snap_dir.iterdir()} if snap_dir.exists() else set()
        p.request_snapshot()
        time.sleep(0.2)
        APP.processEvents()
        self.assertEqual(new_files(snap_dir, before), [])

    def test_config_snapshot_mutation_does_not_leak(self):
        cfg = demo_cfg(imgsz=320)
        p = Pipeline(cfg)
        self.addCleanup(p.shutdown)
        cfg.enabled_classes.clear()
        cfg.conf = 0.1
        self.assertEqual(len(p.config.enabled_classes), len(EVERYDAY_CLASSES))
        self.assertAlmostEqual(p.config.conf, 0.35)


if __name__ == "__main__":
    unittest.main()
