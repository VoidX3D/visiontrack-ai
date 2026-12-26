"""Application configuration: defaults, validation, atomic load/save.

The config is a small JSON file (config/settings.json) next to the project.
All values are validated/clamped on load so a hand-edited or corrupt file can
never crash the app.
"""

from __future__ import annotations

import copy
import json
import logging
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

log = logging.getLogger("visiontrack.config")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "settings.json"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# COCO-80 class names in the exact index order used by YOLO11 pretrained weights.
COCO_CLASSES: list[str] = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush",
]

# Everyday objects worth detecting in a room, desk or street scene.
# Detecting only these COCO classes by default keeps the overlay focused on
# useful objects and avoids noise from animals, airplanes, sports gear, etc.
EVERYDAY_CLASSES: list[int] = [
    0,  # person
    1,  # bicycle
    2,  # car
    3,  # motorcycle
    5,  # bus
    7,  # truck
    24,  # backpack
    25,  # umbrella
    26,  # handbag
    27,  # tie
    28,  # suitcase
    39,  # bottle
    40,  # wine glass
    41,  # cup
    42,  # fork
    43,  # knife
    44,  # spoon
    45,  # bowl
    56,  # chair
    57,  # couch
    58,  # potted plant
    59,  # bed
    60,  # dining table
    62,  # tv
    63,  # laptop
    64,  # mouse
    65,  # remote
    66,  # keyboard
    67,  # cell phone
    68,  # microwave
    69,  # oven
    70,  # toaster
    71,  # sink
    72,  # refrigerator
    73,  # book
    74,  # clock
    75,  # vase
    76,  # scissors
    78,  # hair drier
    79,  # toothbrush
]

EVERYDAY_NAMES: frozenset[str] = frozenset(COCO_CLASSES[i] for i in EVERYDAY_CLASSES)

# Settings schema version. v2 introduced the everyday-class default filter.
CONFIG_VERSION = 2
MAX_ENABLED_CLASS_ID = 999  # custom models may define their own class ids

ALLOWED_IMGSZ = (320, 416, 512, 640)
TARGET_FPS_CHOICES = (0.0, 15.0, 12.0, 10.0, 8.0, 5.0)
SAMPLE_VIDEO_REL = "assets/sample/person-bicycle-car-detection.mp4"
SAMPLE_VIDEO = PROJECT_ROOT / SAMPLE_VIDEO_REL


def default_classes_for_catalog(names: list[str] | tuple[str, ...]) -> list[int]:
    """Pick sensible enabled class ids for a model's class-name list.

    - Standard COCO-80 models (YOLO11n/s/...): everyday objects only.
    - A COCO subset (same names, fewer classes): the everyday ones it contains.
    - Any custom model (unknown class names, e.g. trained for "stone"): all of
      its classes are enabled, because the whole model is purpose-built.
    """
    catalog = [str(n) for n in names]
    if not catalog:
        return []
    if catalog == COCO_CLASSES:
        return list(EVERYDAY_CLASSES)
    if all(name in COCO_CLASSES for name in catalog):
        chosen = [i for i, name in enumerate(catalog) if name in EVERYDAY_NAMES]
        if chosen:
            return chosen
    return list(range(len(catalog)))


def _clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


@dataclass
class AppConfig:
    """Every user-tunable setting. Kept intentionally small and readable."""

    # --- Source -----------------------------------------------------------
    source_type: str = "camera"  # "camera" | "video"
    camera_index: int = 0
    video_path: str = SAMPLE_VIDEO_REL
    loop_video: bool = True
    target_fps: float = 0.0  # 0 = process every frame (max)

    # --- Detection --------------------------------------------------------
    model_path: str = "yolo11n.pt"
    device: str = "auto"  # "auto" | "cpu" | "cuda"
    imgsz: int = 416  # inference / processing resolution
    conf: float = 0.35
    iou: float = 0.45
    enabled_classes: list[int] = field(default_factory=lambda: list(EVERYDAY_CLASSES))

    # --- Tracking & motion ------------------------------------------------
    track_buffer: int = 30  # ByteTrack frames kept for re-association
    forget_timeout_s: float = 2.0  # lost-track overlay expiry
    trail_seconds: float = 1.6  # trail point lifetime (also controls fade)
    trail_points: int = 48  # trail history limit per track
    trail_thickness: int = 2
    motion_threshold: float = 12.0  # px/s on the image plane
    line_enabled: bool = True
    line_orientation: str = "horizontal"  # "horizontal" | "vertical"
    line_position: float = 0.55  # normalized 0..1 along the opposite axis

    # --- Display ----------------------------------------------------------
    show_boxes: bool = True
    show_labels: bool = True
    show_conf: bool = True
    show_ids: bool = True
    show_trails: bool = True
    show_arrows: bool = True
    show_hud: bool = True
    exhibition: bool = False
    config_version: int = CONFIG_VERSION

    # ------------------------------------------------------------------ #
    def copy(self) -> "AppConfig":
        return copy.deepcopy(self)

    def to_dict(self) -> dict[str, Any]:
        return {f.name: copy.deepcopy(getattr(self, f.name)) for f in fields(self)}

    @classmethod
    def from_dict(
        cls, data: dict[str, Any] | None, *, strict: bool = False
    ) -> "AppConfig":
        """Build a validated config from a raw dict.

        With strict=True, wrong-typed values raise ValueError instead of being
        replaced with defaults (used by the settings dialog's validator).
        """
        cfg = cls()
        if not isinstance(data, dict):
            if strict:
                raise ValueError("Configuration must be a JSON object")
            return cfg

        def get_bool(key: str) -> None:
            if key in data:
                val = data[key]
                if isinstance(val, bool):
                    setattr(cfg, key, val)
                elif strict:
                    raise ValueError(f"'{key}' must be true or false")
                else:
                    log.warning("Invalid boolean for %s; keeping default", key)

        def get_float(key: str, lo: float, hi: float) -> None:
            if key in data:
                val = data[key]
                try:
                    num = float(val)
                    if isinstance(val, bool):
                        raise TypeError
                except (TypeError, ValueError):
                    if strict:
                        raise ValueError(f"'{key}' must be a number") from None
                    log.warning("Invalid number for %s; keeping default", key)
                    return
                if strict and not (lo <= num <= hi):
                    raise ValueError(f"'{key}' must be between {lo} and {hi}")
                setattr(cfg, key, _clamp(num, lo, hi))

        def get_int(key: str, lo: int, hi: int) -> None:
            if key in data:
                val = data[key]
                try:
                    if isinstance(val, bool) or (
                        isinstance(val, float) and not val.is_integer()
                    ):
                        raise TypeError
                    num = int(val)
                except (TypeError, ValueError):
                    if strict:
                        raise ValueError(f"'{key}' must be a whole number") from None
                    log.warning("Invalid integer for %s; keeping default", key)
                    return
                if strict and not (lo <= num <= hi):
                    raise ValueError(f"'{key}' must be between {lo} and {hi}")
                setattr(cfg, key, _clamp(num, lo, hi))

        def get_choice(key: str, choices: tuple[str, ...]) -> None:
            if key in data:
                val = data[key]
                if isinstance(val, str) and val in choices:
                    setattr(cfg, key, val)
                elif strict:
                    raise ValueError(f"'{key}' must be one of {', '.join(choices)}")
                else:
                    log.warning("Invalid value for %s; keeping default", key)

        get_choice("source_type", ("camera", "video"))
        get_int("camera_index", 0, 15)
        if "video_path" in data:
            if isinstance(data["video_path"], str) and data["video_path"].strip():
                cfg.video_path = data["video_path"].strip()
            elif strict:
                raise ValueError("'video_path' must be a non-empty string")
        get_bool("loop_video")
        get_float("target_fps", 0.0, 60.0)

        if "model_path" in data:
            if isinstance(data["model_path"], str) and data["model_path"].strip():
                cfg.model_path = data["model_path"].strip()
            elif strict:
                raise ValueError("'model_path' must be a non-empty string")
        get_choice("device", ("auto", "cpu", "cuda"))
        get_int("imgsz", 128, 1280)
        get_float("conf", 0.01, 0.99)
        get_float("iou", 0.05, 0.95)

        version = data.get("config_version", 1)
        if isinstance(version, bool) or not isinstance(version, int):
            version = 1

        if "enabled_classes" in data:
            raw = data["enabled_classes"]
            if isinstance(raw, list):
                clean: set[int] = set()
                bad = False
                for item in raw:
                    if (
                        isinstance(item, bool)
                        or not isinstance(item, int)
                        or not (0 <= item <= MAX_ENABLED_CLASS_ID)
                    ):
                        bad = True
                        break
                    clean.add(item)
                if bad or (strict and not raw):
                    if strict:
                        raise ValueError(
                            "'enabled_classes' must be a non-empty list of class ids"
                        )
                    log.warning("Invalid enabled_classes; keeping default")
                else:
                    cfg.enabled_classes = sorted(clean)
            elif strict:
                raise ValueError("'enabled_classes' must be a list of class ids")

        # Migration from v1 settings: the old default enabled all 80 COCO
        # classes. Switch those configs to the everyday-object selection once.
        if version < CONFIG_VERSION and set(cfg.enabled_classes) == set(
            range(len(COCO_CLASSES))
        ):
            cfg.enabled_classes = list(EVERYDAY_CLASSES)
            log.info(
                "Migrated settings to v%d: everyday object classes enabled by default",
                CONFIG_VERSION,
            )
        cfg.config_version = CONFIG_VERSION

        get_int("track_buffer", 5, 120)
        get_float("forget_timeout_s", 0.3, 10.0)
        get_float("trail_seconds", 0.2, 6.0)
        get_int("trail_points", 4, 240)
        get_int("trail_thickness", 1, 6)
        get_float("motion_threshold", 2.0, 120.0)
        get_bool("line_enabled")
        get_choice("line_orientation", ("horizontal", "vertical"))
        get_float("line_position", 0.1, 0.9)

        for key in (
            "show_boxes",
            "show_labels",
            "show_conf",
            "show_ids",
            "show_trails",
            "show_arrows",
            "show_hud",
            "exhibition",
        ):
            get_bool(key)

        return cfg

    # ------------------------------------------------------------------ #
    @classmethod
    def load(cls, path: Path | str | None = None) -> "AppConfig":
        """Load config from disk; any problem falls back to safe defaults."""
        p = Path(path) if path is not None else CONFIG_PATH
        if not p.exists():
            return cls()
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            log.warning("Could not read config %s (%s); using defaults", p, exc)
            return cls()
        return cls.from_dict(data)

    def save(self, path: Path | str | None = None) -> Path:
        """Atomically write the config (temp file + rename)."""
        p = Path(path) if path is not None else CONFIG_PATH
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        os.replace(tmp, p)
        return p

    # ------------------------------------------------------------------ #
    def resolve_path(self, value: str) -> Path:
        """Resolve a possibly-relative path against the project root."""
        p = Path(value).expanduser()
        return p if p.is_absolute() else (PROJECT_ROOT / p)

    def video_file(self) -> Path:
        return self.resolve_path(self.video_path)

    def model_file(self) -> Path:
        return self.resolve_path(self.model_path)

    def is_sample_video(self) -> bool:
        try:
            return self.video_file().resolve() == SAMPLE_VIDEO.resolve()
        except OSError:
            return False

    def device_for_inference(self) -> str:
        """Resolve 'auto' to a concrete torch device string."""
        if self.device == "cuda":
            try:
                import torch

                if torch.cuda.is_available():
                    return "cuda:0"
            except Exception:  # pragma: no cover - defensive
                pass
            log.warning("CUDA requested but not available; falling back to CPU")
            return "cpu"
        if self.device == "auto":
            try:
                import torch

                if torch.cuda.is_available():
                    return "cuda:0"
            except Exception:  # pragma: no cover
                pass
        return "cpu"


def model_label(model_path: str) -> str:
    """Human-friendly model name for chips and labels."""
    stem = Path(model_path).stem.lower()
    if "yolo11n" in stem:
        return "YOLO11n"
    if "yolo11s" in stem:
        return "YOLO11s"
    if "yolo11m" in stem:
        return "YOLO11m"
    return Path(model_path).name


def imgsz_label(value: int) -> str:
    hints = {
        320: "fastest",
        416: "balanced (default)",
        512: "detailed — better for small objects",
        640: "most precise, slowest",
    }
    return f"{value} px — {hints.get(value, 'custom')}"


def source_label(cfg: AppConfig) -> str:
    if cfg.source_type == "camera":
        return f"Camera {cfg.camera_index}"
    if cfg.is_sample_video():
        return "Demo clip"
    return Path(cfg.video_path).name or "Video file"
