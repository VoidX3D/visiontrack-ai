"""Configuration defaults, validation, clamping and persistence."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from app.config import (
    ALLOWED_IMGSZ,
    COCO_CLASSES,
    CONFIG_VERSION,
    EVERYDAY_CLASSES,
    SAMPLE_VIDEO,
    AppConfig,
    default_classes_for_catalog,
    imgsz_label,
    model_label,
    source_label,
)
from app.detector import cuda_available


class ConfigDefaultsTests(unittest.TestCase):
    def test_defaults(self):
        cfg = AppConfig()
        self.assertEqual(cfg.source_type, "camera")
        self.assertEqual(cfg.camera_index, 0)
        self.assertTrue(cfg.video_path.endswith("person-bicycle-car-detection.mp4"))
        self.assertTrue(cfg.loop_video)
        self.assertEqual(cfg.target_fps, 0.0)
        self.assertEqual(cfg.model_path, "yolo11n.pt")
        self.assertEqual(cfg.device, "auto")
        self.assertEqual(cfg.imgsz, 416)
        self.assertIn(cfg.imgsz, ALLOWED_IMGSZ)
        self.assertAlmostEqual(cfg.conf, 0.35)
        self.assertAlmostEqual(cfg.iou, 0.45)
        self.assertEqual(cfg.enabled_classes, list(EVERYDAY_CLASSES))
        self.assertEqual(len(COCO_CLASSES), 80)
        self.assertEqual(cfg.config_version, CONFIG_VERSION)
        self.assertEqual(cfg.track_buffer, 30)
        self.assertAlmostEqual(cfg.forget_timeout_s, 2.0)
        self.assertAlmostEqual(cfg.trail_seconds, 1.6)
        self.assertEqual(cfg.trail_points, 48)
        self.assertEqual(cfg.trail_thickness, 2)
        self.assertAlmostEqual(cfg.motion_threshold, 12.0)
        self.assertTrue(cfg.line_enabled)
        self.assertEqual(cfg.line_orientation, "horizontal")
        self.assertAlmostEqual(cfg.line_position, 0.55)
        for flag in (
            "show_boxes",
            "show_labels",
            "show_conf",
            "show_ids",
            "show_trails",
            "show_arrows",
            "show_hud",
        ):
            self.assertTrue(getattr(cfg, flag), flag)
        self.assertFalse(cfg.exhibition)

    def test_copy_is_deep(self):
        cfg = AppConfig()
        clone = cfg.copy()
        clone.enabled_classes.append(999)
        clone.conf = 0.9
        self.assertEqual(len(cfg.enabled_classes), len(EVERYDAY_CLASSES))
        self.assertAlmostEqual(cfg.conf, 0.35)

    def test_roundtrip_dict(self):
        cfg = AppConfig(conf=0.6, iou=0.3, imgsz=512, line_orientation="vertical")
        cfg.enabled_classes = [0, 2, 7]
        again = AppConfig.from_dict(cfg.to_dict(), strict=True)
        self.assertEqual(again.to_dict(), cfg.to_dict())

    def test_helper_labels(self):
        self.assertIn("416", imgsz_label(416))
        self.assertIn("YOLO11n", model_label("yolo11n.pt"))
        cfg = AppConfig(source_type="video", video_path=AppConfig().video_path)
        self.assertEqual(source_label(cfg), "Demo clip")
        cfg.video_path = "some/other/clip.mp4"
        self.assertIn("clip.mp4", source_label(cfg))
        cfg = AppConfig(source_type="camera", camera_index=2)
        self.assertIn("2", source_label(cfg))

    def test_video_and_model_paths_resolve(self):
        cfg = AppConfig()
        self.assertTrue(cfg.video_file().exists())
        self.assertTrue(cfg.is_sample_video())
        self.assertTrue(cfg.model_file().exists())
        cfg.video_path = "not/the/sample.mp4"
        self.assertFalse(cfg.is_sample_video())
        self.assertEqual(cfg.resolve_path("rel/file.txt").name, "file.txt")


class ConfigValidationTests(unittest.TestCase):
    def test_non_strict_clamps_out_of_range(self):
        cfg = AppConfig.from_dict(
            {
                "conf": 5.0,
                "iou": -1.0,
                "imgsz": 50,
                "camera_index": 99,
                "track_buffer": 1,
            }
        )
        self.assertEqual(cfg.conf, 0.99)
        self.assertEqual(cfg.iou, 0.05)
        self.assertEqual(cfg.imgsz, 128)
        self.assertEqual(cfg.camera_index, 15)
        self.assertEqual(cfg.track_buffer, 5)

    def test_non_strict_ignores_wrong_types(self):
        defaults = AppConfig()
        cfg = AppConfig.from_dict(
            {
                "conf": "not-a-number",
                "show_boxes": "yes",
                "source_type": "webcam",
                "enabled_classes": "person",
                "video_path": "   ",
                "unknown_key": 123,
            }
        )
        self.assertEqual(cfg.to_dict(), defaults.to_dict())

    def test_non_strict_invalid_class_list_falls_back_to_default(self):
        cfg = AppConfig.from_dict({"enabled_classes": [0, 1, 1000]})
        self.assertEqual(cfg.enabled_classes, list(EVERYDAY_CLASSES))
        cfg = AppConfig.from_dict({"enabled_classes": [-1, 2]})
        self.assertEqual(cfg.enabled_classes, list(EVERYDAY_CLASSES))

    def test_custom_model_class_ids_above_79_are_valid(self):
        cfg = AppConfig.from_dict({"enabled_classes": [0, 95, 120]}, strict=True)
        self.assertEqual(cfg.enabled_classes, [0, 95, 120])

    def test_legacy_all_classes_config_migrates_to_everyday(self):
        legacy = {"enabled_classes": list(range(80))}  # no config_version
        cfg = AppConfig.from_dict(legacy)
        self.assertEqual(cfg.enabled_classes, list(EVERYDAY_CLASSES))
        self.assertEqual(cfg.config_version, CONFIG_VERSION)

    def test_v2_all_classes_choice_is_preserved(self):
        explicit = {
            "enabled_classes": list(range(80)),
            "config_version": CONFIG_VERSION,
        }
        self.assertEqual(AppConfig.from_dict(explicit).enabled_classes, list(range(80)))
        self.assertEqual(
            AppConfig.from_dict(explicit, strict=True).enabled_classes,
            list(range(80)),
        )

    def test_everyday_set_focuses_on_everyday_objects(self):
        for name in (
            "person",
            "laptop",
            "cell phone",
            "bottle",
            "chair",
            "car",
            "book",
        ):
            self.assertIn(name, [COCO_CLASSES[i] for i in EVERYDAY_CLASSES])
        for idx in (
            4,
            14,
            22,
            32,
            45 + 1,
        ):  # airplane, bird, zebra, sports ball, banana
            self.assertNotIn(idx, EVERYDAY_CLASSES)
        self.assertEqual(len(set(EVERYDAY_CLASSES)), len(EVERYDAY_CLASSES))

    def test_default_classes_for_catalog(self):
        self.assertEqual(
            default_classes_for_catalog(COCO_CLASSES), list(EVERYDAY_CLASSES)
        )
        # COCO subset: everyday names it contains are enabled, airplane is not
        self.assertEqual(
            default_classes_for_catalog(["person", "car", "airplane"]), [0, 1]
        )
        # custom model with non-COCO names: everything enabled
        self.assertEqual(default_classes_for_catalog(["stone", "rock"]), [0, 1])
        self.assertEqual(default_classes_for_catalog(["person", "stone"]), [0, 1])
        self.assertEqual(default_classes_for_catalog([]), [])

    def test_classes_are_sorted_and_deduplicated(self):
        cfg = AppConfig.from_dict({"enabled_classes": [3, 0, 3, 2]}, strict=True)
        self.assertEqual(cfg.enabled_classes, [0, 2, 3])

    def test_non_dict_input(self):
        self.assertEqual(AppConfig.from_dict([1, 2]).to_dict(), AppConfig().to_dict())
        with self.assertRaises(ValueError):
            AppConfig.from_dict(["nope"], strict=True)

    def test_strict_rejects_bad_values(self):
        bad_payloads = [
            {"conf": 1.5},
            {"iou": 0.0},
            {"imgsz": 12},
            {"show_boxes": "yes"},
            {"source_type": "webcam"},
            {"line_orientation": "diagonal"},
            {"enabled_classes": []},
            {"enabled_classes": [0, 1000]},
            {"enabled_classes": [-1]},
            {"enabled_classes": [True]},
            {"enabled_classes": "all"},
            {"video_path": ""},
            {"model_path": "  "},
            {"conf": "high"},
            {"track_buffer": 3.5},
        ]
        for payload in bad_payloads:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    AppConfig.from_dict(payload, strict=True)

    def test_strict_accepts_partial_valid(self):
        cfg = AppConfig.from_dict({"conf": 0.5, "enabled_classes": [0, 2]}, strict=True)
        self.assertEqual(cfg.conf, 0.5)
        self.assertEqual(cfg.enabled_classes, [0, 2])
        # untouched values keep defaults
        self.assertEqual(cfg.iou, 0.45)
        self.assertEqual(cfg.imgsz, 416)

    def test_everyday_classes_subset(self):
        self.assertTrue(set(EVERYDAY_CLASSES).issubset(set(range(len(COCO_CLASSES)))))
        self.assertIn(0, EVERYDAY_CLASSES)  # person
        self.assertIn(63, EVERYDAY_CLASSES)  # laptop
        self.assertIn(67, EVERYDAY_CLASSES)  # cell phone
        self.assertNotIn(4, EVERYDAY_CLASSES)  # airplane

    def test_device_resolution(self):
        if not cuda_available():
            self.assertEqual(AppConfig(device="auto").device_for_inference(), "cpu")
            self.assertEqual(AppConfig(device="cpu").device_for_inference(), "cpu")
            # explicit cuda without a GPU falls back safely instead of crashing
            self.assertEqual(AppConfig(device="cuda").device_for_inference(), "cpu")


class ConfigPersistenceTests(unittest.TestCase):
    def test_load_missing_returns_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = AppConfig.load(Path(tmp) / "nope.json")
            self.assertEqual(cfg.to_dict(), AppConfig().to_dict())

    def test_load_corrupt_returns_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text("{not valid json", encoding="utf-8")
            self.assertEqual(AppConfig.load(path).to_dict(), AppConfig().to_dict())
            path.write_text("[1, 2, 3]", encoding="utf-8")
            self.assertEqual(AppConfig.load(path).to_dict(), AppConfig().to_dict())

    def test_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "settings.json"
            cfg = AppConfig(
                source_type="video",
                imgsz=320,
                conf=0.42,
                line_orientation="vertical",
                show_trails=False,
            )
            cfg.enabled_classes = [0, 2]
            saved = cfg.save(path)
            self.assertEqual(saved, path)
            data = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(data["imgsz"], 320)
            loaded = AppConfig.load(path)
            self.assertEqual(loaded.to_dict(), cfg.to_dict())
            # no temp files left behind
            self.assertEqual([p.name for p in path.parent.iterdir()], ["settings.json"])

    def test_load_partial_merges_with_defaults(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "settings.json"
            path.write_text(json.dumps({"conf": 0.7, "imgsz": 640}), encoding="utf-8")
            cfg = AppConfig.load(path)
            self.assertEqual(cfg.conf, 0.7)
            self.assertEqual(cfg.imgsz, 640)
            self.assertEqual(cfg.iou, 0.45)

    def test_sample_video_exists_on_disk(self):
        self.assertTrue(SAMPLE_VIDEO.is_file(), SAMPLE_VIDEO)
        self.assertGreater(SAMPLE_VIDEO.stat().st_size, 1_000_000)


if __name__ == "__main__":
    unittest.main()
