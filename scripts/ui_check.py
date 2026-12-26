"""Scripted visual check for VisionTrack AI on a real display.

Launches the real MainWindow with the real pipeline, drives it through the main
workflows (idle, demo clip, settings, exhibition, split view, error state) and
saves window grabs to outputs/ui_shots/ for review.

Usage: .venv/bin/python scripts/ui_check.py [--quick]
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from app import __app_name__, __version__  # noqa: E402
from app.config import AppConfig, OUTPUT_DIR, SAMPLE_VIDEO_REL  # noqa: E402
from app.logging_setup import setup_logging  # noqa: E402
from app.main_window import HelpDialog, MainWindow  # noqa: E402
from app.settings_dialog import SettingsDialog  # noqa: E402
from app.theme import apply_theme  # noqa: E402

SHOTS = OUTPUT_DIR / "ui_shots"
SHOTS.mkdir(parents=True, exist_ok=True)


def pump(app: QApplication, seconds: float) -> None:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        app.processEvents()
        time.sleep(0.01)


def grab(widget, name: str) -> None:
    path = SHOTS / name
    ok = widget.grab().save(str(path))
    print(
        f"[grab] {name}: ok={ok} exists={path.exists()} size={path.stat().st_size if path.exists() else 0}"
    )


def main() -> int:
    quick = "--quick" in sys.argv
    logger = setup_logging(console=True)
    app = QApplication(sys.argv)
    app.setApplicationName(__app_name__)
    app.setApplicationVersion(__version__)
    apply_theme(app)

    cfg = AppConfig.load()
    cfg.source_type = "camera"  # start in idle on the real default config
    cfg.loop_video = True
    win = MainWindow(cfg.copy())
    win.show()
    app.processEvents()
    pump(app, 0.8)
    grab(win, "01_studio_idle.png")
    if quick:
        win.close()
        pump(app, 0.5)
        return 0

    # --- Running the demo clip -------------------------------------------------
    win._start_demo()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 20 and win.pipeline.state != "running":
        pump(app, 0.1)
    print(f"[state] after start: {win.pipeline.state} ({time.monotonic() - t0:.2f}s)")
    pump(app, 7.0)
    print(
        f"[state] running: state={win.pipeline.state} display_seq={(win.pipeline.latest_display() or {}).get('seq')}"
    )
    grab(win, "02_studio_running_demo.png")

    # Pause
    win.pipeline.toggle_pause()
    pump(app, 0.9)
    grab(win, "03_studio_paused.png")
    win.pipeline.toggle_pause()
    pump(app, 1.2)

    # Snapshot
    win._on_snapshot_clicked()
    pump(app, 0.8)

    # Recording on/off
    win.pipeline.set_recording(True)
    pump(app, 3.6)
    grab(win, "04_studio_recording.png")
    win.pipeline.set_recording(False)
    pump(app, 0.8)

    # Toggle chips off: labels+trails+arrows for a cleaner view? capture one toggled state
    for key in ("show_trails", "show_arrows"):
        pass

    # Collapse sidebar
    win._set_sidebar_collapsed(True)
    pump(app, 0.5)
    grab(win, "05_studio_sidebar_collapsed.png")
    win._set_sidebar_collapsed(False)
    pump(app, 0.4)

    # Settings dialog (modal exec would block; show() and grab directly)
    dlg = SettingsDialog(win.pipeline.config.copy(), win)
    dlg.show()
    pump(app, 0.6)
    grab(dlg, "06_settings_detection.png")
    for i in range(dlg.nav.count()):
        dlg.nav.setCurrentRow(i)
        pump(app, 0.25)
        grab(dlg, f"06_settings_page{i}.png")
    dlg.reject()
    pump(app, 0.3)

    # Export buttons
    win._on_export_csv()
    win._on_export_json()
    pump(app, 0.4)

    # Exhibition mode
    if os.environ.get("VT_TRACE_EXPO"):
        import traceback

        _orig_ex = win._set_exhibition

        def _traced_ex(on):
            print(
                f"[trace] _set_exhibition({on}) state={win.pipeline.state}", flush=True
            )
            if not on:
                traceback.print_stack(limit=7)
            return _orig_ex(on)

        win._set_exhibition = _traced_ex
    win._set_exhibition(True)
    pump(app, 2.4)
    print(
        f"[expo] after enter: exhibition={win._exhibition} state={win.pipeline.state} "
        f"fullscreen={win.isFullScreen()} frames={win.canvas.has_frames()}",
        flush=True,
    )
    grab(win, "07_exhibition.png")
    if win.canvas.has_frames():
        win._split_btn.setChecked(True)
        pump(app, 1.2)
        print(
            f"[expo] after split: exhibition={win._exhibition} split={win.canvas.split} "
            f"checked={win._split_btn.isChecked()}",
            flush=True,
        )
        grab(win, "08_exhibition_split.png")
        win._split_btn.setChecked(False)
        pump(app, 0.5)
    win._set_exhibition(False)
    pump(app, 1.2)
    grab(win, "09_studio_after_exhibition.png")

    # Stop -> idle overlay
    win._on_stop_clicked()
    pump(app, 1.2)
    grab(win, "10_studio_idle_after_stop.png")

    # Error overlay: missing video file
    bad = win.pipeline.config.copy()
    bad.source_type = "video"
    bad.video_path = "/tmp/opencode/definitely_missing_video.mp4"
    win._apply_and_save(bad)
    win._on_start_clicked()
    pump(app, 2.5)
    print(f"[state] missing video: {win.pipeline.state} err={win.pipeline.last_error}")
    grab(win, "11_error_missing_video.png")
    win._on_stop_clicked()
    pump(app, 0.8)

    # Reset to demo source for next run; reset stats
    win._start_demo()
    t0 = time.monotonic()
    while time.monotonic() - t0 < 20 and win.pipeline.state != "running":
        pump(app, 0.1)
    pump(app, 2.2)
    win._on_reset_clicked()
    pump(app, 1.0)
    grab(win, "12_studio_after_reset.png")
    win._on_stop_clicked()
    pump(app, 1.0)

    # Help dialog
    help_dlg = HelpDialog(win)
    help_dlg.show()
    pump(app, 0.5)
    grab(help_dlg, "13_help_dialog.png")
    help_dlg.reject()
    pump(app, 0.2)

    # Restore config to pristine defaults so the check does not leave demo mode forced
    win.close()
    pump(app, 0.8)

    # Save config cleanup: leave camera default
    clean = AppConfig()
    try:
        clean.save()
    except OSError as exc:  # pragma: no cover
        logger.warning("Could not reset config: %s", exc)
    print("[done] UI check finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
