"""Real CPU inference tests for the YOLO11n + ByteTrack detector wrapper."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from app.config import COCO_CLASSES, PROJECT_ROOT
from app.detector import (
    Detector,
    DetectorError,
    _normalise_names,
    _tracker_yaml,
    available_devices,
    cuda_available,
    read_model_classes,
    resolve_device,
    validate_model_path,
)
from app.tracking import Detection

BUS_IMAGE = str(
    Path(os.path.dirname(__import__("ultralytics").__file__)) / "assets" / "bus.jpg"
)


class DetectorConfigTests(unittest.TestCase):
    def test_available_devices_always_has_cpu(self):
        devices = dict(available_devices())
        self.assertIn("auto", devices)
        self.assertIn("cpu", devices)
        self.assertEqual("cuda" in devices, cuda_available())

    def test_resolve_device(self):
        self.assertEqual(resolve_device("cpu"), "cpu")
        if cuda_available():
            self.assertEqual(resolve_device("auto"), "cuda:0")
        else:
            self.assertEqual(resolve_device("auto"), "cpu")
            self.assertEqual(resolve_device("cuda"), "cpu")  # graceful fallback

    def test_missing_model_raises_friendly_error(self):
        with self.assertRaises(DetectorError) as ctx:
            validate_model_path("does_not_exist_model.pt")
        self.assertIn("Model file not found", str(ctx.exception))
        self.assertIn("does_not_exist_model.pt", str(ctx.exception))

    def test_empty_file_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "empty.pt"
            bad.write_bytes(b"")
            with self.assertRaises(DetectorError):
                validate_model_path(str(bad))

    def test_bundled_model_validates(self):
        path = validate_model_path("yolo11n.pt")
        self.assertTrue(path.is_file())
        self.assertEqual(path.parent, PROJECT_ROOT)

    def test_tracker_yaml_generated_with_buffer(self):
        path = _tracker_yaml(17)
        self.assertTrue(path.is_file())
        text = path.read_text(encoding="utf-8")
        self.assertIn("tracker_type: bytetrack", text)
        self.assertIn("track_buffer: 17", text)
        self.assertEqual(_tracker_yaml(999).name, "bytetrack_b120.yaml")
        self.assertEqual(_tracker_yaml(1).name, "bytetrack_b5.yaml")
        self.assertIn(
            "track_buffer: 120", _tracker_yaml(999).read_text(encoding="utf-8")
        )

    def test_read_model_classes_for_bundled_models(self):
        for name in ("yolo11n.pt", "yolo11s.pt"):
            with self.subTest(model=name):
                self.assertTrue((PROJECT_ROOT / name).is_file())
                names = read_model_classes(name)
                self.assertEqual(names, COCO_CLASSES)
        # The returned list is a copy of the cache
        names = read_model_classes("yolo11n.pt")
        names.append("mutated")
        self.assertEqual(len(read_model_classes("yolo11n.pt")), 80)

    def test_read_model_classes_bad_inputs_return_none(self):
        self.assertIsNone(read_model_classes("no_such_model_xyz.pt"))
        with tempfile.TemporaryDirectory() as tmp:
            junk = Path(tmp) / "junk.pt"
            junk.write_bytes(b"not a torch checkpoint")
            self.assertIsNone(read_model_classes(str(junk)))
            empty = Path(tmp) / "empty.pt"
            empty.write_bytes(b"")
            self.assertIsNone(read_model_classes(str(empty)))

    def test_read_classes_from_custom_checkpoint(self):
        """A custom-trained .pt with its own classes (e.g. stone) is readable."""
        import warnings

        from ultralytics import YOLO

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "stones.pt"
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = YOLO("yolo11n.yaml")
                model.model.names = {0: "stone", 1: "person", 2: "laptop"}
                model.save(str(path))
            self.assertEqual(
                read_model_classes(str(path)), ["stone", "person", "laptop"]
            )

    def test_normalise_names_orders_dict_and_list(self):
        self.assertEqual(_normalise_names({2: "c", 0: "a", 1: "b"}), ["a", "b", "c"])
        self.assertEqual(_normalise_names(["x", "y"]), ["x", "y"])
        self.assertEqual(_normalise_names(None), [])

    def test_unloaded_detector_raises_and_empty_frame_guard(self):
        det = Detector()
        with self.assertRaises(DetectorError):
            det.infer(
                np.zeros((64, 64, 3), dtype=np.uint8), conf=0.3, iou=0.45, imgsz=320
            )
        self.assertFalse(det.ready)
        # loading invalid path fails cleanly and leaves detector unloaded
        with self.assertRaises(DetectorError):
            det.ensure_loaded("nope_model.pt", "cpu")
        self.assertFalse(det.ready)


class DetectorInferenceTests(unittest.TestCase):
    det: Detector
    frame: np.ndarray

    @classmethod
    def setUpClass(cls):
        cls.det = Detector()
        cls.det.ensure_loaded("yolo11n.pt", "cpu")
        cls.frame = cv2.imread(BUS_IMAGE)
        assert cls.frame is not None, BUS_IMAGE

    def test_loaded_metadata(self):
        self.assertTrue(self.det.ready)
        self.assertEqual(self.det.device, "cpu")
        self.assertIn("YOLO11n", self.det.label)
        names = self.det.class_names()
        self.assertEqual(len(names), 80)
        self.assertEqual(names[0], "person")
        self.assertEqual(names[5], "bus")
        self.assertEqual(names[2], "car")
        self.assertEqual(COCO_CLASSES[5], "bus")

    def test_real_detections_on_bus_image(self):
        self.det.reset_tracker()
        dets = self.det.infer(self.frame, conf=0.25, iou=0.45, imgsz=416)
        self.assertGreater(len(dets), 2)
        h, w = self.frame.shape[:2]
        for d in dets:
            self.assertIsInstance(d, Detection)
            self.assertGreaterEqual(d.conf, 0.25)
            self.assertLessEqual(d.conf, 1.0)
            self.assertTrue(0 <= d.x1 < d.x2 <= w, d)
            self.assertTrue(0 <= d.y1 < d.y2 <= h, d)
            self.assertTrue(d.cls_name)
            self.assertEqual(d.cls_name, COCO_CLASSES[d.cls_id])
        classes = {d.cls_name for d in dets}
        self.assertIn("bus", classes)
        self.assertIn("person", classes)
        top_bus = max((d for d in dets if d.cls_name == "bus"), key=lambda d: d.conf)
        self.assertGreater(top_bus.conf, 0.6)
        self.assertGreaterEqual(sum(1 for d in dets if d.cls_name == "person"), 3)

    def test_track_ids_assigned(self):
        self.det.reset_tracker()
        first = self.det.infer(self.frame, conf=0.25, iou=0.45, imgsz=416)
        self.assertTrue(any(d.track_id is not None for d in first))
        ids1 = {d.track_id for d in first if d.track_id is not None}
        second = self.det.infer(self.frame, conf=0.25, iou=0.45, imgsz=416)
        ids2 = {d.track_id for d in second if d.track_id is not None}
        self.assertTrue(ids1 and ids2)
        # the static scene keeps the bus ID across frames
        bus1 = {
            d.track_id for d in first if d.cls_name == "bus" and d.track_id is not None
        }
        bus2 = {
            d.track_id for d in second if d.cls_name == "bus" and d.track_id is not None
        }
        self.assertTrue(bus1)
        self.assertTrue(bus1 & bus2, (bus1, bus2))

    def test_reset_tracker_restarts_ids(self):
        self.det.reset_tracker()
        first = self.det.infer(self.frame, conf=0.25, iou=0.45, imgsz=416, classes=[5])
        self.assertEqual(len(first), 1)
        self.assertEqual(first[0].cls_name, "bus")
        self.assertEqual(first[0].track_id, 1)
        self.det.reset_tracker()
        again = self.det.infer(self.frame, conf=0.25, iou=0.45, imgsz=416, classes=[5])
        self.assertEqual(len(again), 1)
        self.assertEqual(again[0].track_id, 1)

    def test_class_filter(self):
        self.det.reset_tracker()
        only_people = self.det.infer(
            self.frame, conf=0.25, iou=0.45, imgsz=416, classes=[0]
        )
        self.assertTrue(only_people)
        self.assertTrue(
            all(d.cls_id == 0 and d.cls_name == "person" for d in only_people)
        )

    def test_empty_classes_skip_inference(self):
        self.assertEqual(
            self.det.infer(self.frame, conf=0.25, iou=0.45, imgsz=320, classes=[]), []
        )
        # unknown class ids are filtered out -> no inference, empty result
        self.assertEqual(
            self.det.infer(self.frame, conf=0.25, iou=0.45, imgsz=320, classes=[999]),
            [],
        )

    def test_high_confidence_threshold_filters_results(self):
        self.det.reset_tracker()
        strict = self.det.infer(self.frame, conf=0.97, iou=0.45, imgsz=416)
        for d in strict:
            self.assertGreaterEqual(d.conf, 0.97)
        lenient = self.det.infer(self.frame, conf=0.2, iou=0.45, imgsz=416)
        self.assertGreaterEqual(len(lenient), len(strict))

    def test_custom_track_buffer_and_small_frame(self):
        self.det.reset_tracker()
        dets = self.det.infer(
            self.frame, conf=0.25, iou=0.45, imgsz=320, classes=[5], track_buffer=15
        )
        self.assertTrue(dets)
        self.assertTrue(
            (Path(PROJECT_ROOT) / "config" / "runtime" / "bytetrack_b15.yaml").is_file()
        )
        small = cv2.resize(self.frame, (160, 120))
        out = self.det.infer(small, conf=0.25, iou=0.45, imgsz=320)
        self.assertIsInstance(out, list)
        for d in out:
            self.assertLessEqual(d.x2, 160)
            self.assertLessEqual(d.y2, 120)
        # back to default buffer for other tests
        self.det.infer(
            self.frame, conf=0.25, iou=0.45, imgsz=320, classes=[5], track_buffer=30
        )

    def test_blank_frame_returns_list(self):
        self.det.reset_tracker()
        blank = np.full((240, 320, 3), 127, dtype=np.uint8)
        dets = self.det.infer(blank, conf=0.35, iou=0.45, imgsz=320)
        self.assertIsInstance(dets, list)
        self.assertEqual(dets, [])

    def test_invalid_frames_raise_detector_error(self):
        for bad in (None, np.zeros((0, 0, 3), dtype=np.uint8)):
            with self.assertRaises(DetectorError):
                self.det.infer(bad, conf=0.3, iou=0.45, imgsz=320)


if __name__ == "__main__":
    unittest.main()
