"""Renderer tests: never-crash behaviour, option toggles, config presets."""

from __future__ import annotations

import unittest

import numpy as np

from app.analytics import CrossingLine
from app.config import AppConfig
from app.renderer import HudInfo, RenderOptions, render_frame
from app.tracking import Detection, TrackManager, TrailStore


def solid_frame(w=640, h=360, color=(40, 60, 80)):
    frame = np.zeros((h, w, 3), dtype=np.uint8)
    frame[:, :] = color
    return frame


class RendererOptionTests(unittest.TestCase):
    def test_from_config_defaults(self):
        opts = RenderOptions.from_config(AppConfig())
        self.assertTrue(opts.show_boxes and opts.show_labels and opts.show_ids)
        self.assertTrue(opts.show_trails and opts.show_arrows and opts.show_hud)
        self.assertFalse(opts.exhibition)

    def test_from_config_respects_toggles(self):
        cfg = AppConfig(
            show_boxes=False,
            show_labels=False,
            show_ids=False,
            show_trails=False,
            show_arrows=False,
            show_hud=False,
        )
        opts = RenderOptions.from_config(cfg)
        self.assertFalse(
            any(
                (
                    opts.show_boxes,
                    opts.show_labels,
                    opts.show_ids,
                    opts.show_trails,
                    opts.show_arrows,
                    opts.show_hud,
                )
            )
        )

    def test_exhibition_forces_everything_visible(self):
        cfg = AppConfig(
            exhibition=True,
            show_boxes=False,
            show_labels=False,
            show_ids=False,
            show_trails=False,
            show_arrows=False,
            show_hud=False,
            trail_thickness=1,
        )
        opts = RenderOptions.from_config(cfg)
        self.assertTrue(opts.exhibition)
        self.assertTrue(
            all(
                (
                    opts.show_boxes,
                    opts.show_labels,
                    opts.show_ids,
                    opts.show_trails,
                    opts.show_arrows,
                    opts.show_hud,
                )
            )
        )
        self.assertGreaterEqual(opts.trail_thickness, 2)


class RendererBehaviourTests(unittest.TestCase):
    def _tracks(self):
        tm = TrackManager(forget_timeout_s=5.0, motion_threshold=5.0)
        d1 = Detection(100, 80, 180, 260, 0.91, 0, "person", track_id=1)
        d2 = Detection(300, 150, 460, 260, 0.83, 2, "car", track_id=2)
        tm.update([d1], now=0.0)
        tm.update([], now=0.1)
        d1b = Detection(130, 84, 210, 264, 0.93, 0, "person", track_id=1)
        # both tracks matched in the same frame: track 1 moving, track 2 static
        tm.update([d1b, d2], now=0.2)
        return tm.visible_tracks()

    def test_returns_copy_without_modifying_input(self):
        frame = solid_frame()
        original = frame.copy()
        tracks = self._tracks()
        trails = {1: [(100.0, 150.0, 0.1), (130.0, 170.0, 0.2)], 2: [(10.0, 10.0, 0.0)]}
        crossing = CrossingLine("horizontal", 0.55)
        hud = HudInfo(fps=8.5, latency_ms=120, recording=True, recording_elapsed_s=4.0)
        out = render_frame(
            frame, tracks, trails, RenderOptions(), crossing=crossing, hud=hud
        )
        self.assertEqual(out.shape, frame.shape)
        self.assertEqual(out.dtype, np.uint8)
        self.assertIsNot(out, frame)
        np.testing.assert_array_equal(frame, original)
        # something was drawn
        self.assertGreater(int(np.abs(out.astype(int) - frame.astype(int)).sum()), 0)

    def test_nothing_drawn_when_all_options_off(self):
        frame = solid_frame()
        opts = RenderOptions(
            show_boxes=False,
            show_labels=False,
            show_conf=False,
            show_ids=False,
            show_trails=False,
            show_arrows=False,
            show_hud=False,
        )
        out = render_frame(
            frame, self._tracks(), {1: [(1.0, 1.0, 0.0), (2.0, 2.0, 0.1)]}, opts
        )
        np.testing.assert_array_equal(out, frame)

    def test_individual_layers_leave_traces(self):
        frame = solid_frame()
        tracks = self._tracks()
        trails = {1: [(100.0, 150.0, 0.1), (130.0, 170.0, 0.2)]}

        def opt(**kw):
            base = dict(
                show_boxes=False,
                show_labels=False,
                show_conf=False,
                show_ids=False,
                show_trails=False,
                show_arrows=False,
                show_hud=False,
            )
            base.update(kw)
            return RenderOptions(**base)

        def differs(o, **rkw):
            out = render_frame(frame, tracks, trails, o, **rkw)
            return int(np.abs(out.astype(int) - frame.astype(int)).sum()) > 0

        self.assertTrue(differs(opt(show_boxes=True)))
        self.assertTrue(differs(opt(show_labels=True)))
        self.assertTrue(differs(opt(show_trails=True)))
        self.assertTrue(differs(opt(show_arrows=True)))
        self.assertTrue(differs(opt(show_hud=True), hud=HudInfo(fps=9, latency_ms=100)))
        self.assertTrue(differs(opt(), crossing=CrossingLine("vertical", 0.5)))

    def test_labels_toggle_changes_output(self):
        frame = solid_frame()
        tracks = self._tracks()
        base = dict(show_trails=False, show_arrows=False, show_hud=False)
        with_labels = render_frame(
            frame, tracks, None, RenderOptions(show_labels=True, **base)
        )
        without = render_frame(
            frame, tracks, None, RenderOptions(show_labels=False, **base)
        )
        # boxes still drawn in both, labels add extra pixels
        self.assertGreater(
            int(np.abs(with_labels.astype(int) - without.astype(int)).sum()), 0
        )

    def test_exhibition_mode_draws_larger_labels(self):
        frame = solid_frame(1280, 720)
        tracks = self._tracks()
        base = dict(show_trails=False, show_arrows=False, show_hud=False)
        normal = render_frame(
            frame, tracks, None, RenderOptions(exhibition=False, **base)
        )
        expo = render_frame(frame, tracks, None, RenderOptions(exhibition=True, **base))
        self.assertGreater(int(np.abs(expo.astype(int) - normal.astype(int)).sum()), 0)

    def test_crossing_line_draws_directional_counts(self):
        frame = solid_frame()
        line = CrossingLine("horizontal", 0.55)
        line.update(1, 0.5, 0.1, 0.0)
        line.update(1, 0.5, 0.9, 1.0)  # down
        opts = RenderOptions(
            show_boxes=False,
            show_labels=False,
            show_trails=False,
            show_arrows=False,
            show_hud=False,
        )
        out = render_frame(frame, None, None, opts, crossing=line)
        self.assertGreater(int(np.abs(out.astype(int) - frame.astype(int)).sum()), 0)

    def test_malformed_tracks_do_not_crash(self):
        frame = solid_frame()
        bad_tracks = [
            None,
            object(),
            {"id": 1},
            type(
                "T", (), {"id": 2, "visible": True, "bbox": (1, 2), "center": (5, 5)}
            )(),
            type(
                "T",
                (),
                {
                    "id": 3,
                    "visible": True,
                    "bbox": (-50, -50, 5000, 5000),
                    "center": (-20, -20),
                    "cls_name": "x",
                    "confidence": 2.0,
                    "speed": 0,
                    "vx": 0,
                    "vy": 0,
                    "color": (255, 0, 0),
                    "direction": "Still",
                    "hits": 1,
                    "uid": 3,
                },
            )(),
        ]
        out = render_frame(
            frame, bad_tracks, None, RenderOptions(), hud=HudInfo(fps=1, latency_ms=1)
        )
        self.assertEqual(out.shape, frame.shape)
        self.assertEqual(out.dtype, np.uint8)

    def test_out_of_bounds_boxes_and_trails_are_clamped(self):
        frame = solid_frame(320, 240)
        tm = TrackManager(forget_timeout_s=5.0, motion_threshold=1.0)
        tm.update(
            [Detection(-200, -100, 900, 700, 0.9, 0, "person", track_id=1)], now=0.0
        )
        tm.update(
            [Detection(-200, -100, 900, 700, 0.9, 0, "person", track_id=1)], now=0.2
        )
        trails = {1: [(-500.0, -500.0, 0.0), (9999.0, 9999.0, 0.2)]}
        out = render_frame(
            frame,
            tm.visible_tracks(),
            trails,
            RenderOptions(),
            hud=HudInfo(fps=5, latency_ms=50),
            now=0.2,
        )
        self.assertEqual(out.shape, frame.shape)

    def test_tiny_frames_and_edge_positions(self):
        for w, h in ((60, 40), (160, 90), (200, 400)):
            frame = solid_frame(w, h)
            tm = TrackManager(forget_timeout_s=5.0)
            # bbox near the top edge (label must fall inside the frame)
            for i in range(3):
                tm.update(
                    [Detection(1, 1, 2, 2, min(w, h), 0, "person", track_id=1)],
                    now=i * 0.1,
                )
            out = render_frame(
                frame,
                tm.visible_tracks(),
                {1: [(1.0, 1.0, 0.0), (2.0, 2.0, 0.1)]},
                RenderOptions(),
                crossing=CrossingLine("horizontal", 0.1),
                hud=HudInfo(
                    fps=12.3, latency_ms=99, recording=True, recording_elapsed_s=65.0
                ),
            )
            self.assertEqual(out.shape, (h, w, 3))
            self.assertEqual(out.dtype, np.uint8)

    def test_empty_and_invalid_inputs(self):
        self.assertIsNone(render_frame(None))
        empty = np.zeros((0, 0, 3), dtype=np.uint8)
        res = render_frame(empty)
        self.assertEqual(res.size, 0)
        # grayscale frames are converted, not rejected
        gray = np.full((100, 160), 80, dtype=np.uint8)
        out = render_frame(gray, [], None, RenderOptions())
        self.assertEqual(out.shape, (100, 160, 3))

    def test_render_with_trails_following_track_ids(self):
        frame = solid_frame(400, 300)
        tm = TrackManager(forget_timeout_s=5.0, motion_threshold=10.0)
        ts = TrailStore(max_points=20, max_age_s=2.0)
        for i in range(6):
            x = 40 + i * 30
            tm.update(
                [Detection(x, 50, x + 50, 150, 0.9, 0, "person", track_id=7)],
                now=i * 0.1,
            )
            cx, cy = tm.visible_tracks()[0].center
            ts.add(7, cx, cy, i * 0.1)
        snap = ts.snapshot(0.5)
        self.assertIn(7, snap)
        out = render_frame(frame, tm.visible_tracks(), snap, RenderOptions(), now=0.5)
        self.assertGreater(int(np.abs(out.astype(int) - frame.astype(int)).sum()), 0)


if __name__ == "__main__":
    unittest.main()
