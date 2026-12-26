#!/usr/bin/env python3
"""VisionTrack AI — launcher.

Real-time object detection (YOLO11n) + tracking (ByteTrack) desktop app with
a PySide6 monitoring console and Exhibition presentation mode.

Run:  .venv/bin/python main.py      (or ./run.sh)
"""

from __future__ import annotations

import logging
import os
import sys
import traceback


def main() -> int:
    # Import Qt lazily so --version / --help stay fast.
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication, QMessageBox

    app = QApplication(sys.argv)
    app.setApplicationName("VisionTrack AI")
    app.setApplicationDisplayName("VisionTrack AI")
    app.setOrganizationName("VisionTrack")
    app.setApplicationVersion("1.0.0")

    # Theme + fonts + logging before any window exists.
    from app import theme
    from app.logging_setup import setup_logging

    setup_logging()
    log = logging.getLogger("visiontrack.main")
    theme.apply_theme(app)

    # Friendly top-level error handling (never a raw traceback in the UI).
    def excepthook(exc_type, exc_value, exc_tb):
        message = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        log.error("Unhandled exception:\n%s", message)
        try:
            QMessageBox.critical(
                None,
                "VisionTrack AI — Unexpected error",
                "Something went wrong, but the app is still running.\n\n"
                f"{exc_type.__name__}: {exc_value}\n\n"
                "Details were written to outputs/logs/app.log.",
            )
        except Exception:
            pass

    sys.excepthook = excepthook

    from app.config import AppConfig
    from app.main_window import MainWindow

    try:
        cfg = AppConfig.load()
    except Exception as exc:  # pragma: no cover - load() is defensive already
        log.exception("Configuration could not be loaded: %s", exc)
        QMessageBox.warning(
            None,
            "VisionTrack AI — Settings",
            f"Configuration could not be loaded ({exc}).\nBuilt-in defaults will be used.",
        )
        cfg = AppConfig()

    log.info(
        "VisionTrack AI starting · source=%s/%s · model=%s · device=%s · imgsz=%s",
        cfg.source_type,
        cfg.camera_index if cfg.source_type == "camera" else cfg.video_path,
        cfg.model_path,
        cfg.device,
        cfg.imgsz,
    )

    window = MainWindow(cfg)
    window.show()
    # Focus the canvas so Space and other single-key shortcuts work immediately.
    window.canvas.setFocus(Qt.FocusReason.OtherFocusReason)
    return int(app.exec())


if __name__ == "__main__":
    if "--version" in sys.argv:
        from app import __version__

        print(f"VisionTrack AI {__version__}")
        raise SystemExit(0)
    if os.environ.get("QT_QPA_PLATFORM") == "offscreen":
        os.environ.setdefault("QT_LOGGING_RULES", "qt.qpa.*=false")
    raise SystemExit(main())
