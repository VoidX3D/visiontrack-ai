"""Video/camera source tests (synthetic clips + bundled sample metadata)."""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.config import SAMPLE_VIDEO, SAMPLE_VIDEO_REL
from app.sources import (
    CameraInfo,
    CameraSource,
    SourceEnded,
    SourceError,
    VideoSource,
    create_source,
    list_cameras,
    probe_video,
)


def write_test_video(
    path: Path, frames: int = 6, fps: float = 20.0, size=(96, 64)
) -> None:
    w, h = size
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError("MJPG writer unavailable for test video")
    for i in range(frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[:, :, 0] = (i * 40) % 256
        cv2.rectangle(frame, (i * 5, 10), (i * 5 + 30, 50), (255, 255, 255), -1)
        writer.write(frame)
    writer.release()


class ProbeTests(unittest.TestCase):
    def test_probe_bundled_sample(self):
        info = probe_video(SAMPLE_VIDEO_REL)
        self.assertEqual(info["width"], 768)
        self.assertEqual(info["height"], 432)
        self.assertAlmostEqual(info["fps"], 12.0, delta=0.2)
        self.assertGreater(info["frame_count"], 600)
        self.assertAlmostEqual(info["duration_s"], 53.9, delta=1.0)
        self.assertEqual(info["name"], "person-bicycle-car-detection.mp4")
        self.assertTrue(Path(info["path"]).is_absolute())

    def test_probe_missing_file(self):
        with self.assertRaises(SourceError) as ctx:
            probe_video("definitely_missing_video_12345.mp4")
        msg = str(ctx.exception)
        self.assertIn("Video file not found", msg)
        self.assertIn("demo clip", msg.lower())

    def test_probe_directory_and_garbage_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(SourceError):
                probe_video(tmp)
            garbage = Path(tmp) / "garbage.mp4"
            garbage.write_bytes(b"this is not a video" * 100)
            with self.assertRaises(SourceError) as ctx:
                probe_video(garbage)
            self.assertIn("garbage.mp4", str(ctx.exception))
            empty = Path(tmp) / "empty.mp4"
            empty.write_bytes(b"")
            with self.assertRaises(SourceError):
                probe_video(empty)


class VideoSourceTests(unittest.TestCase):
    def test_invalid_file_raises_source_error(self):
        with self.assertRaises(SourceError):
            VideoSource("no_such_video_file.mp4").open()

    def test_opens_sample_and_reads_frames(self):
        src = VideoSource(SAMPLE_VIDEO, loop=True)
        src.open()
        try:
            self.assertEqual(src.width, 768)
            self.assertEqual(src.height, 432)
            self.assertAlmostEqual(src.native_fps, 12.0, delta=0.2)
            self.assertEqual(src.kind, "video")
            frame = src.read()
            self.assertEqual(frame.shape, (432, 768, 3))
            self.assertEqual(frame.dtype, np.uint8)
        finally:
            src.close()
        self.assertIsNone(src._cap)
        with self.assertRaises(SourceError):
            src.read()  # closed source

    def test_short_clip_non_looping_ends(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "short.avi"
            write_test_video(path, frames=6, fps=20.0)
            info = probe_video(path)
            self.assertEqual(info["width"], 96)
            self.assertEqual(info["height"], 64)
            src = VideoSource(path, loop=False)
            src.open()
            self.assertEqual(src.kind, "video")
            frames = []
            try:
                for _ in range(6):
                    frames.append(src.read())
                self.assertEqual(len(frames), 6)
                self.assertTrue(all(f.shape == (64, 96, 3) for f in frames))
                # the frames are distinct (different red channel)
                self.assertNotEqual(int(frames[0][0, 0, 0]), int(frames[-1][0, 0, 0]))
                with self.assertRaises(SourceEnded):
                    src.read()
            finally:
                src.close()

    def test_short_clip_looping_wraps_around(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "short.avi"
            write_test_video(path, frames=4, fps=25.0)
            src = VideoSource(path, loop=True)
            src.open()
            try:
                for _ in range(4):
                    src.read()
                wrapped = src.read()  # 5th read wraps to the start
                self.assertEqual(wrapped.shape, (64, 96, 3))
                self.assertGreaterEqual(src.looped, 1)
            finally:
                src.close()

    def test_relative_path_resolves_against_project_root(self):
        src = VideoSource(SAMPLE_VIDEO_REL, loop=True)
        self.assertTrue(src.path.is_absolute())
        self.assertTrue(src.path.exists())


class CameraTests(unittest.TestCase):
    def test_list_cameras_returns_camera_info(self):
        cams = list_cameras()
        self.assertIsInstance(cams, list)
        seen = set()
        for cam in cams:
            self.assertIsInstance(cam, CameraInfo)
            self.assertNotIn(cam.path, seen)
            seen.add(cam.path)
            self.assertTrue(cam.name)

    def test_missing_camera_raises_friendly_error(self):
        src = CameraSource(15)
        with self.assertRaises(SourceError) as ctx:
            src.open()
        msg = str(ctx.exception)
        self.assertIn("Camera 15", msg)
        self.assertIn("demo clip", msg.lower())

    def test_duplicate_camera_handle_is_refused(self):
        CameraSource._open_devices.add(0)
        try:
            with self.assertRaises(SourceError) as ctx:
                CameraSource(0).open()
            self.assertIn("already in use", str(ctx.exception))
        finally:
            CameraSource._open_devices.discard(0)

    def test_read_before_open_raises(self):
        with self.assertRaises(SourceError):
            CameraSource(0).read()


class FactoryTests(unittest.TestCase):
    def test_create_source(self):
        video = create_source("video", video_path=SAMPLE_VIDEO_REL, loop=False)
        self.assertIsInstance(video, VideoSource)
        self.assertFalse(video.loop)
        cam = create_source("camera", camera_index=3)
        self.assertIsInstance(cam, CameraSource)
        self.assertEqual(cam.index, 3)
        with self.assertRaises(SourceError):
            create_source("microwave")


if __name__ == "__main__":
    unittest.main()
