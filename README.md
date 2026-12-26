# VisionTrack AI

**Real-time AI object detection & motion tracking — exhibition-ready desktop console.**

VisionTrack AI is a native PySide6 application that runs YOLO11 detection
(YOLO11n / YOLO11s) and ByteTrack multi-object tracking locally on your machine
(CPU is enough). It turns
a webcam or video file into a clean monitoring dashboard: annotated live video,
persistent tracking IDs, fading motion trails, directional crossing counts,
analytics charts, snapshots, video recording, CSV/JSON export and a dedicated
full-screen **Exhibition Mode**. Everything works offline — no cloud, accounts,
database or external APIs.

---

## Quick start

The project folder already contains a working `.venv`. From this directory:

```bash
./run.sh                 # recommended
# or
.venv/bin/python main.py
```

- `./run.sh --version` prints the version.
- On first start `config/settings.json` is created automatically with sensible defaults.
- **Default source is Camera 0** (the built-in webcam). If no camera is available,
  the app shows a friendly error with a one-click **Run demo clip** fallback, or
  pick **Demo clip — sample video** in the source selector at the bottom bar.
- Everything runs on CPU. The first inference takes a few seconds while PyTorch
  and the model load; after that frames flow at interactive rates.

### Reinstalling elsewhere

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
./run.sh
```

`requirements.txt` pins the tested versions (Python 3.14, PySide6-Essentials
6.12.1, Ultralytics 8.4.257, OpenCV 5.1, NumPy 2.5, Pillow 13, CPU PyTorch
2.16). `yolo11n.pt` (fast) and `yolo11s.pt` (more accurate, slower) are bundled
in the project folder; the app never downloads models at runtime.

---

## Features

| Area | What you get |
|---|---|
| **Detection** | YOLO11 pretrained on COCO, focused by default on **40 everyday objects** — person, bicycle, car, bus, truck, backpack, handbag, bottle, cup, chair, couch, laptop, cell phone, book, clock and similar. Irrelevant COCO classes (airplane, animals, sports gear, food…) are filtered out before tracking, so they never appear as boxes or IDs. Bundled **YOLO11n** (fast) and **YOLO11s** (more accurate); custom `.pt` models are supported and expose their own classes. Adjustable confidence/IoU, inference size, target FPS. Label pills show ID, class, confidence %. |
| **Tracking** | ByteTrack (via Ultralytics) with stable numeric IDs, separate visible vs **recently lost** tracks, entry/exit events, ID reuse protection across tracker resets. |
| **Motion trails** | Per-track color-coded trail from bbox centers, bounded history, fades and shortens over time, auto-removed after timeout, configurable length/thickness/visibility. |
| **Motion analysis** | Per-track velocity & speed in **image-plane pixels/second** (not real-world speed), 8-way direction, optional motion arrows, moving-object highlight. |
| **Directional line counting** | Dashed virtual line (horizontal or vertical, position adjustable) with hysteresis; counts Up/Down or Left/Right crossings, drawn on video and in the sidebar. |
| **Analytics** | Objects now, recently lost, unique tracks, cumulative detection events, avg inference latency, processing FPS, frame size, objects-by-class bars, objects-over-time sparkline, recent activity log, session timer, reset. |
| **Studio UI** | Dark graphite theme with cyan accent, top status bar, large central feed with HUD, collapsible analytics sidebar, bottom control bar, settings dialog. |
| **Exhibition Mode** | Full-screen presentation layout: maximized feed with larger labels, single-line key metrics strip, compact "detection vs tracking" explainer, big transport controls, **Split view** (raw input side-by-side with annotated output), one-click Reset for the next visitor. Starts automatically when you enter from idle. |
| **Capture & export** | Annotated JPEG snapshots (`S`), annotated MP4 recording (`R`) with red REC badge on video, CSV history + JSON session export. |
| **Sources** | Webcam selection with duplicate-device filtering, local video files (MP4/AVI/MOV/MKV/WebM/M4V) with optional loop, bundled demo clip; switch sources without restarting the app. |
| **Reliability** | Capture/process threads, single-slot latest-frame mailbox (drops stale frames), bounded history/events, never blocks the UI thread, friendly error overlays, rotating logs, clean shutdown and resource release. |

---

## Controls & shortcuts

**Bottom control bar (Studio):** Start · Stop · Pause/Resume · Source selector ·
Boxes · Labels · IDs · Trails · Arrows toggle chips · Snapshot · Record ·
Settings · Reset.

**Top bar:** app status chips (source, model + device, state, FPS), Studio /
Exhibition switch, Settings and Help buttons.

| Shortcut | Action |
|---|---|
| `Space` | Pause / resume processing (when a session is running or paused) |
| `S` | Save annotated snapshot to `outputs/snapshots/` |
| `R` | Start / stop video recording (`outputs/recordings/`) |
| `E` or `F11` | Enter / exit Exhibition Mode |
| `Esc` | Exit Exhibition Mode |
| `Ctrl+R` | Reset session statistics (objects, tracks, crossing counts, charts) |
| `Ctrl+,` | Open Settings |
| `F1` or `H` | Open Help |

Settings dialog pages: **Detection** (bundled model picker — YOLO11n or YOLO11s —
custom model path, device, inference size, target FPS, confidence, IoU),
**Classes** (list read from the selected model, search, Everyday / All / None,
"Show all COCO classes"), **Tracking & Motion** (track buffer, forget timeout,
motion threshold, trail length/points/thickness, line on/off/orientation/position),
**Camera & Source** (camera/video, camera list refresh, video file browser, loop),
**Display & Output** (overlay toggles, outputs folder). Settings are validated
before applying and saved to `config/settings.json`.

By default only the **40 everyday COCO classes** are enabled; the other 40
(airplane, animals, sports gear, food…) are hidden and ignored unless you press
**All** or **Show all COCO classes**. Custom `.pt` models show their own classes
instead, with everything enabled by default.

> Note: changing a **source**, **model** or **device** restarts the running
> session. Changing detection parameters (confidence, IoU, inference size,
> enabled classes, track buffer) restarts tracking while keeping the session
> counters. Display toggles, trail settings, motion threshold and crossing
> line settings apply live. Moving the crossing line or changing its
> orientation resets the crossing counts.

---

## Exhibition Mode — live demo procedure

1. Launch the app (`./run.sh`). It opens in Studio mode, default camera 0.
2. Press **`E`** (or click **Exhibition** in the top bar). The window goes
   full-screen; if idle it starts the current source automatically.
   - With no webcam, click **Run demo clip** on the start screen first, or pick
     the demo clip in the source selector before entering Exhibition Mode.
3. The operator sees: slim top bar (brand, state, FPS, **Exit Exhibition**),
   the large annotated feed, a metrics strip (objects now · unique tracks ·
   detection events · FPS · crossing counts · avg inference · session time),
   the detection/tracking explainer, and large controls: Start, Stop,
   Pause, Snapshot, Record, Reset, **Split view**.
4. Between visitors press **Reset** (or `Ctrl+R`) to clear counters, tracks,
   trails, charts and crossing counts and start fresh — no restart needed.
5. Useful during a demo: `Space` pause/resume, `S` snapshot, `R` record,
   **Split view** to show raw input next to the annotated result.
6. Press **`Esc`** or **Exit Exhibition** to return to Studio with all settings
   and layout restored.

For an unattended booth: pre-select the demo clip (it loops by default),
enter Exhibition Mode, and optionally enable recording (`R`) or capture
snapshots (`S`). Everything runs offline from the bundled model and clip.

---

## What the metrics mean (honest definitions)

| Metric | Meaning |
|---|---|
| **Objects now** | Number of tracked objects visible in the latest processed frame. |
| **Recently lost** | Tracks not matched in the current frame but still within the forget timeout (they may reappear with the same ID). |
| **Unique tracks** | Cumulative number of distinct tracking IDs created this session (a new ID is counted each time the tracker starts a new track). Not a count of unique people. |
| **Detection events** | Cumulative sum of detection boxes across all processed frames. The same object contributes once per frame. |
| **Processing FPS** | Measured rate of processed frames (sliding window), not the camera's nominal frame rate. |
| **Avg inference** | Rolling average wall time per detection+tracking step in milliseconds. |
| **Motion speed / arrows** | Image-plane displacement between observations in **pixels per second**, with an EMA-smoothed velocity. This is **not** calibrated real-world speed. Arrows appear only for tracks moving faster than the motion threshold. |
| **Directional crossings** | Counts of track centers crossing the virtual line, with a dead-band (hysteresis) to suppress jitter. Horizontal line counts Down/Up; vertical line counts Right/Left. Counts reset when the line is moved or the session is reset. |

Object-group counts in the sidebar reflect the **current frame**, while
"Unique tracks" and "Detection events" are cumulative for the session.

---

## Outputs & configuration

```
outputs/
  snapshots/    annotated JPEG snapshots           snapshot_YYYYMMDD-HHMMSS.jpg
  recordings/   annotated MP4 (or AVI fallback)    session_YYYYMMDD-HHMMSS.mp4
  exports/      session JSON and CSV exports       session_*.json, history_*.csv
  logs/         rotating application log           app.log (1 MB × 3)
config/
  settings.json   user settings (created on first launch; safe to delete to reset)
  runtime/        generated ByteTrack tracker configs
  ui_assets/      generated check/chevron glyphs for the UI
```

Nothing is deleted automatically; snapshots/recordings/exports use unique
timestamps so earlier files are preserved. `config/settings.json` stores source
selection, model/device, thresholds, class filters, trail/tracking options,
overlay toggles, crossing line settings and exhibition state. The app never
uploads anything.

---

## Architecture

```
main.py                  Launcher: QApplication, theme, logging, unhandled-exception guard, MainWindow
app/
  config.py              AppConfig dataclass: defaults, validation/clamping/migration, atomic load/save, COCO + everyday class lists
  sources.py             Camera enumeration (dedupes metadata nodes), CameraSource, VideoSource, probe_video
  detector.py            YOLO11 wrapper, device selection, model/class-name validation, ByteTrack YAML generation, inference
  tracking.py            TrackManager (EMA velocity, direction, visible/lost, epoch-tagged UIDs), TrailStore
  analytics.py           CrossingLine (hysteresis) + SessionAnalytics (counters, FPS, history, events, export)
  renderer.py            OpenCV/PIL overlay rendering: boxes, label pills, trails, arrows, line, HUD, REC badge
  recorder.py            Snapshots, single-active VideoRecorder, CSV/JSON export, output folders
  pipeline.py            Qt Pipeline(QObject): capture thread, processing thread, state machine, commands
  theme.py               Palette, QSS dark theme, fonts (Lato + fallback), vector QPainter icons
  widgets.py             VideoCanvas (letterbox, overlays, split view), StatTile, charts, event log, toast
  settings_dialog.py     Tabbed settings dialog with validation
  main_window.py         Studio + Exhibition layouts, shortcuts, analytics refresh, help dialog
  logging_setup.py       Rotating file logging (outputs/logs/app.log)
scripts/
  ui_check.py            End-to-end UI smoke script (real window, screenshots in outputs/ui_shots/)
tests/                   143 unittest tests (stdlib unittest)
prototype_main.py        Original 32-line OpenCV prototype, preserved untouched
yolo11n.pt, yolo11s.pt   Bundled YOLO11 weights (fast / more accurate)
assets/sample/           Bundled CC BY 4.0 demo clip + attribution
```

**Processing pipeline:** `Capture thread` opens the source and publishes the
newest raw frame into a single-slot mailbox (older unprocessed frames are
dropped) → `Processing thread` loads the model lazily, runs the selected YOLO11 model + ByteTrack,
updates tracks/trails/analytics, renders overlays, handles snapshot/recording,
and publishes the annotated frame → `UI thread` polls at ~30 Hz, converts to
`QImage` and paints. Tracking state is independent of rendering and UI, so the
pipeline can be driven headlessly (as the tests do).

**Tested target:** Intel Core i5-8350U (4 cores), 14 GB RAM, integrated
graphics, no CUDA. Measured on this machine: roughly 110–190 ms per frame at
`imgsz=416`, i.e. about 5–8 processed FPS on a 1280×720 camera or the 768×432
demo clip. Lower inference size (320) or a target FPS cap (e.g. 8) keeps CPU
load comfortable; CUDA is auto-detected when present.

---

## Tests

```bash
.venv/bin/python -m unittest discover -s tests -v
```

143 tests, about 25–30 seconds on CPU (the detector and pipeline suites load the
real models; the custom-model test builds a tiny checkpoint). Coverage:

- `test_config.py` — everyday-class defaults, clamping, strict validation, v1→v2 migration, custom class ids, corrupt files, save/load round-trip
- `test_tracking.py` — stable IDs, duplicate/None IDs, visible vs lost, per-track expiry, EMA velocity/direction, epoch-tagged UIDs
- `test_trails.py` — minimum points, point/age limits, gap reset, pruning, reconfiguration
- `test_crossing.py` — hysteresis, all four directions, jitter rejection, independent tracks, reset/reconfigure
- `test_analytics.py` — current vs cumulative counters, FPS/latency windows, events, history bounds, reset, export
- `test_renderer.py` — each overlay layer modifies pixels, options respected, malformed/out-of-bounds input safe, tiny frames
- `test_detector.py` — real CPU inference on Ultralytics' `bus.jpg` (bus + persons), class filters, ID persistence/reset, friendly errors, class-name reading from bundled/custom/corrupt checkpoints
- `test_sources.py` — video probing, looping vs end-of-stream, invalid/missing files, camera errors, duplicate-handle guard
- `test_recorder.py` — snapshot/video write & read-back, single-active recorder guard, CSV/JSON exports
- `test_pipeline.py` — headless end-to-end session on the demo clip: start → running → frames → pause/resume → snapshot → record → reset → live config changes → stop; missing-video error and recovery; clip-ended and restart

Optional UI walkthrough (requires a display; saves screenshots and exercises the
real window, settings dialog, exhibition mode, split view, error overlay):

```bash
.venv/bin/python scripts/ui_check.py
```

It leaves the default settings file in place when finished.

---

## Troubleshooting

| Symptom | What to do |
|---|---|
| **"Camera unavailable"** or camera busy | Close other apps using the camera (browsers, video calls), pick another camera in Settings → Camera & Source, or click **Run demo clip** / choose **Demo clip — sample video** in the source selector. |
| **No camera detected at all** | The idle screen and error overlay offer **Run demo clip**; no webcam is required for an exhibition. |
| **Video file not found** | Re-pick the file in Settings → Camera & Source (or the source selector's *Choose video file…*). Relative paths are resolved against the project folder. |
| **Model file missing** | Keep `yolo11n.pt` / `yolo11s.pt` in the project folder, or browse to another local YOLO `.pt` in Settings → Detection. The app never downloads models. |
| **Phone or small object missed** | Raise Processing resolution to 512 or 640 in Settings → Detection (more detail, slower on CPU) or switch to the bundled YOLO11s model. Keep the object within a few metres and well lit. |
| **Stones / custom objects not detected** | COCO models have no stone/rock class. Train or obtain a YOLO `.pt` model for those objects and pick it under Settings → Detection → Model weights; its classes appear automatically on the Classes page. |
| **First detection takes several seconds** | PyTorch and the model load on the first frame of the first session; later starts are faster. The UI shows a "Starting session…" overlay meanwhile. |
| **Low FPS on CPU** | Keep YOLO11n (YOLO11s is ~2–3× slower), lower inference size to 320/416 in Settings, set a target FPS (e.g. 8 or 10), turn off Trails/Arrows, or close other CPU-heavy apps. Expect ~5–8 FPS with YOLO11n at 416 on an i5-8350U. |
| **Labels look unusual on the feed** | On-video labels use the bundled DejaVu Sans Condensed font files (fast rasterization); the UI uses Lato. Falls back to Pillow's default font if neither exists. |
| **Overlay/counting oddities** | Open Help (`F1`) for metric definitions; use **Reset** (`Ctrl+R`) to clear session counters; move the line in Settings → Tracking & Motion (this resets crossing counts). |
| **App settings seem broken** | Delete `config/settings.json`; defaults are regenerated on next launch. Logs are in `outputs/logs/app.log`. |

---

## Limitations & honest notes

- **Tracking identity is not perfect.** ByteTrack links detections by motion and
  overlap, not appearance. IDs can swap or be re-created after long occlusions,
  when objects overlap densely, or when someone leaves and re-enters. IDs are
  tracking numbers — **not biometric identities**.
- **Counts are image-plane estimates.** Line crossings use the track center
  with hysteresis; very fast or briefly undetected objects can be missed or, in
  dense scenes, counted more than once. Speed is pixels/second, not calibrated
  real-world units.
- **Pretrained COCO models.** The bundled YOLO11n/YOLO11s weights know only the
  80 COCO classes. By default the 40 everyday classes are enabled (person,
  vehicles, bags, tableware, furniture, electronics, appliances, personal
  items) and the remaining COCO classes (airplane, animals, sports gear, food…)
  are filtered out at detection time. **There is no "stone"/"rock" class in
  COCO** — stones and other non-COCO objects are not recognised by the bundled
  weights; they require a custom-trained YOLO model selected in Settings →
  Detection. Small or distant objects (a phone across a room) need a higher
  processing resolution or YOLO11s, both slower on CPU. False positives can
  still occur on texture/line patterns.
- **Model accuracy is not guaranteed.** "Everyday" filtering removes
  irrelevant classes but does not make the detector perfect; confidence is a
  model score, not a guarantee.
- **Performance depends on CPU.** No GPU acceleration is required, but frame
  rate is bounded by inference latency; the UI stays responsive regardless.
- **Recording frame rate** is measured from the frames actually processed, so
  the saved video plays at real-time speed even when processing is slower than
  the source.
- **Hardware-specific paths.** Camera capture uses V4L2 on Linux; camera
  enumeration falls back to probing indices on other platforms. Verified on
  this machine's Wayland session with an integrated webcam; other cameras and
  X11 were not separately verified.

---

## Optional: fine-tuning / Kaggle workflow (not required)

The shipped pretrained YOLO11n/YOLO11s weights are the supported baseline and
the app never depends on training, datasets or Kaggle credentials. If you later
want to detect custom classes (for example stones):

1. Train a YOLO detection model separately (for example on a Kaggle notebook
   with a GPU) using a dataset whose license permits your use; follow the
   dataset's attribution and redistribution terms.
2. Validate on a held-out split before use.
3. Put the resulting `.pt` file in the project folder and select it under
   Settings → Detection (Bundled model list or Model weights path). **Model
   selection requires a restart of the session.** The Classes page reads that
   model's own class names and enables all of them by default, and the extra
   file appears in the Bundled model picker.
4. If the custom model behaves poorly, switch back to `yolo11n.pt` or
   `yolo11s.pt` — no other changes are needed.

Training is deliberately kept out of the runtime app so the exhibition works
offline with a single local weights file.

---

## Credits & licenses

- **Demo clip:** `assets/sample/person-bicycle-car-detection.mp4` from
  [Intel IoT DevKit sample-videos](https://github.com/intel-iot-devkit/sample-videos),
  licensed under **CC BY 4.0**. See `assets/sample/README.md`.
- **YOLO11 weights (`yolo11n.pt`, `yolo11s.pt`):** Ultralytics (AGPL-3.0 for
  the Ultralytics package; review Ultralytics licensing before redistribution).
- **ByteTrack tracker configuration:** generated by `app/detector.py` based on
  Ultralytics' default ByteTrack settings.
- **Fonts:** UI uses system Lato when available; video labels use system DejaVu
  Sans Condensed.
