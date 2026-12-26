"""Snapshots, video recording guards and CSV/JSON export tests."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.recorder import (
    RecorderError,
    VideoRecorder,
    ensure_output_dirs,
    export_history_csv,
    export_session_json,
    save_frame_image,
    save_snapshot,
)


def frame(w=160, h=90, i=0):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :] = (30 + i * 10, 90, 200 - i * 10)
    cv2.putText(
        img, f"F{i}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2
    )
    return img


class OutputDirsTests(unittest.TestCase):
    def test_ensure_output_dirs_creates_structure(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = ensure_output_dirs(Path(tmp))
            for key in ("snapshots", "recordings", "exports", "logs"):
                self.assertTrue(dirs[key].is_dir(), key)
            self.assertEqual(dirs["base"], Path(tmp))


class SnapshotTests(unittest.TestCase):
    def test_save_snapshot_writes_readable_jpeg(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = save_snapshot(frame(), root=Path(tmp))
            self.assertTrue(path.is_file())
            self.assertEqual(path.suffix, ".jpg")
            self.assertIn(path.parent.name, ("snapshots",))
            self.assertGreater(path.stat().st_size, 1000)
            img = cv2.imread(str(path))
            self.assertIsNotNone(img)
            self.assertEqual(img.shape, (90, 160, 3))

    def test_two_snapshots_same_second_get_unique_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            p1 = save_snapshot(frame(), root=Path(tmp))
            p2 = save_snapshot(frame(), root=Path(tmp))
            self.assertNotEqual(p1, p2)
            self.assertTrue(p1.exists() and p2.exists())

    def test_snapshot_rejects_missing_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            for bad in (None, np.zeros((0, 0, 3), dtype=np.uint8)):
                with self.assertRaises(RecorderError):
                    save_snapshot(bad, root=Path(tmp))

    def test_save_frame_image_named(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = save_frame_image(frame(), "custom_name", root=Path(tmp))
            self.assertEqual(path.name, "custom_name.jpg")
            self.assertIsNotNone(cv2.imread(str(path)))


class VideoRecorderTests(unittest.TestCase):
    def test_records_and_reads_back_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rec = VideoRecorder(root=root)
            self.assertFalse(rec.active)
            path = rec.start(frame(160, 90), fps=10.0)
            self.assertTrue(rec.active)
            self.assertTrue(path.is_file())
            self.assertEqual(rec.path, path)
            self.assertEqual(rec.frames_written, 1)
            for i in range(1, 9):
                self.assertTrue(rec.write(frame(160, 90, i)))
            self.assertEqual(rec.frames_written, 9)
            self.assertAlmostEqual(rec.fps, 10.0)
            self.assertGreaterEqual(rec.elapsed_s, 0.0)
            final = rec.stop()
            self.assertEqual(final, path)
            self.assertFalse(rec.active)
            self.assertIsNone(rec.path)
            self.assertIsNone(rec._writer) if hasattr(rec, "_writer") else None
            self.assertGreater(path.stat().st_size, 0)
            cap = cv2.VideoCapture(str(path))
            try:
                self.assertTrue(cap.isOpened())
                count = 0
                while True:
                    ok, img = cap.read()
                    if not ok:
                        break
                    self.assertEqual(img.shape, (90, 160, 3))
                    count += 1
                self.assertGreaterEqual(count, 8)
                self.assertLessEqual(count, 9)
            finally:
                cap.release()

    def test_single_active_recording_guard(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = VideoRecorder(root=root)
            second = VideoRecorder(root=root)
            first.start(frame(), fps=8.0)
            try:
                with self.assertRaises(RecorderError):
                    first.start(frame(), fps=8.0)
                with self.assertRaises(RecorderError):
                    second.start(frame(), fps=8.0)
                self.assertFalse(second.active)
                self.assertTrue(second.write(frame()) is False)
                self.assertIsNone(second.stop())
            finally:
                first.stop()
            # once stopped a new recording may start again
            second.start(frame(), fps=8.0)
            self.assertTrue(second.active)
            p2 = second.stop()
            self.assertIsNotNone(p2)
            self.assertTrue(p2.exists())

    def test_start_requires_valid_frame(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = VideoRecorder(root=Path(tmp))
            for bad in (None, np.zeros((0, 0, 3), dtype=np.uint8)):
                with self.assertRaises(RecorderError):
                    rec.start(bad)
            self.assertFalse(rec.active)

    def test_write_before_start_and_after_stop_returns_false(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = VideoRecorder(root=Path(tmp))
            self.assertFalse(rec.write(frame()))
            rec.start(frame(), fps=6.0)
            rec.stop()
            self.assertFalse(rec.write(frame()))

    def test_write_resizes_mismatched_frame_and_handles_gray(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = VideoRecorder(root=Path(tmp))
            rec.start(frame(160, 90), fps=5.0)
            try:
                # different size is resized to the recording size
                ok = rec.write(np.full((50, 80, 3), 120, dtype=np.uint8))
                self.assertTrue(ok)
                gray = np.full((90, 160), 66, dtype=np.uint8)
                self.assertTrue(rec.write(gray))
                self.assertFalse(rec.write(None))
                self.assertFalse(rec.write(np.zeros((0, 0, 3), dtype=np.uint8)))
                self.assertEqual(rec.frames_written, 3)
            finally:
                path = rec.stop()
            self.assertTrue(path and path.exists())

    def test_stop_without_start_is_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            rec = VideoRecorder(root=Path(tmp))
            self.assertIsNone(rec.stop())


class ExportTests(unittest.TestCase):
    def test_export_json(self):
        payload = {
            "generated_at": "2026-01-01 12:00:00",
            "elapsed_s": 12.5,
            "unique_tracks": 4,
            "history": [{"elapsed_s": 0.0, "objects_visible": 1}],
            "events": [{"seq": 1, "message": "Session started"}],
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = export_session_json(payload, root=Path(tmp))
            self.assertTrue(path.is_file())
            self.assertEqual(path.suffix, ".json")
            self.assertEqual(path.parent.name, "exports")
            loaded = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(loaded, payload)
            # a second export never overwrites the first
            path2 = export_session_json(payload, root=Path(tmp))
            self.assertNotEqual(path, path2)
            self.assertTrue(path.exists())

    def test_export_csv_with_tuple_and_dict_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [(0.0, 2), (0.25, 3), (0.5, 1)]
            path = export_history_csv(rows, root=Path(tmp))
            self.assertTrue(path.is_file())
            self.assertEqual(path.suffix, ".csv")
            with path.open(newline="", encoding="utf-8") as fh:
                data = list(csv.reader(fh))
            self.assertEqual(data[0], ["elapsed_s", "objects_visible"])
            self.assertEqual(data[1:], [["0.0", "2"], ["0.25", "3"], ["0.5", "1"]])

            dict_rows = [
                {"elapsed_s": 1.25, "objects_visible": 4},
                {"elapsed_s": 1.5, "objects_visible": 0},
            ]
            path2 = export_history_csv(dict_rows, root=Path(tmp))
            self.assertNotEqual(path, path2)
            with path2.open(newline="", encoding="utf-8") as fh:
                data2 = list(csv.reader(fh))
            self.assertEqual(data2[1:], [["1.25", "4"], ["1.5", "0"]])

    def test_export_csv_empty_and_malformed_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = export_history_csv([], root=Path(tmp))
            lines = path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(lines, ["elapsed_s,objects_visible"])
            path2 = export_history_csv(["bad", (1,), None, (2.0, 5)], root=Path(tmp))
            lines2 = path2.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(lines2[-1], "2.0,5")
            self.assertEqual(len(lines2), 2)


if __name__ == "__main__":
    unittest.main()
