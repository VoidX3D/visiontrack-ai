"""TrackManager / Detection unit tests (no model or camera required)."""

from __future__ import annotations

import unittest

from app.tracking import TRACK_PALETTE, Detection, TrackManager, TrackState, track_color


def det(tid, x1, y1, x2, y2, conf=0.9, cls_id=0, cls_name="person"):
    return Detection(x1, y1, x2, y2, conf, cls_id, cls_name, track_id=tid)


class DetectionTests(unittest.TestCase):
    def test_center(self):
        d = det(1, 10, 20, 30, 60)
        self.assertEqual(d.center, (20.0, 40.0))

    def test_clamped_inside_bounds(self):
        c = det(1, -20, -10, 700, 500).clamped(640, 480)
        self.assertGreaterEqual(c.x1, 0)
        self.assertGreaterEqual(c.y1, 0)
        self.assertLessEqual(c.x2, 640)
        self.assertLessEqual(c.y2, 480)
        self.assertAlmostEqual(c.x2, 640.0)
        self.assertAlmostEqual(c.y2, 480.0)

    def test_clamped_degenerate_box_keeps_min_size(self):
        c = det(1, 700, 500, 650, 450).clamped(640, 480)
        self.assertLess(c.x1, c.x2)
        self.assertLess(c.y1, c.y2)
        self.assertLessEqual(c.x2, 640)
        self.assertLessEqual(c.y2, 480)

    def test_clamped_preserves_metadata(self):
        c = det(7, -5, -5, 50, 50, conf=0.66, cls_id=2, cls_name="car").clamped(
            320, 240
        )
        self.assertEqual(c.track_id, 7)
        self.assertAlmostEqual(c.conf, 0.66)
        self.assertEqual(c.cls_name, "car")


class TrackManagerTests(unittest.TestCase):
    def test_detections_without_track_id_are_ignored(self):
        tm = TrackManager()
        created = tm.update([det(None, 10, 10, 50, 50)], now=1.0)
        self.assertEqual(created, [])
        self.assertEqual(len(tm), 0)

    def test_duplicate_ids_in_one_frame_count_once(self):
        tm = TrackManager()
        created = tm.update([det(4, 10, 10, 50, 50), det(4, 12, 10, 52, 50)], now=1.0)
        self.assertEqual(len(created), 1)
        self.assertEqual(tm.visible_count, 1)
        self.assertEqual(tm.all_tracks()[0].hits, 1)

    def test_ids_stay_stable_across_frames(self):
        tm = TrackManager()
        created = tm.update([det(5, 100, 100, 140, 180)], now=0.0)
        self.assertEqual(len(created), 1)
        for i in range(1, 6):
            created = tm.update(
                [det(5, 100 + i * 2, 100, 140 + i * 2, 180)], now=i * 0.1
            )
            self.assertEqual(created, [])
        tracks = tm.visible_tracks()
        self.assertEqual(len(tracks), 1)
        tr = tracks[0]
        self.assertEqual(tr.id, 5)
        self.assertEqual(tr.hits, 6)
        self.assertEqual(tr.cls_name, "person")
        self.assertTrue(tr.visible)

    def test_new_tracks_reported_and_counted(self):
        tm = TrackManager()
        created = tm.update(
            [
                det(1, 0, 0, 40, 80),
                det(2, 100, 100, 140, 180, cls_id=2, cls_name="car"),
            ],
            now=1.0,
        )
        self.assertEqual(sorted(t.id for t in created), [1, 2])
        self.assertEqual(tm.visible_count, 2)
        self.assertEqual(tm.lost_count, 0)

    def test_velocity_direction_and_still(self):
        tm = TrackManager(forget_timeout_s=2.0, motion_threshold=12.0)
        # static object stays "Still"
        for i in range(4):
            tm.update([det(1, 100, 100, 140, 180)], now=i * 0.1)
        self.assertEqual(tm.all_tracks()[0].direction, "Still")
        self.assertFalse(tm.all_tracks()[0].is_moving(12.0))
        # moving right at 200 px/s
        for i in range(4, 10):
            x = 100 + (i - 3) * 20  # +20 px per 0.1 s = 200 px/s
            tm.update([det(1, x, 100, x + 40, 180)], now=i * 0.1)
        tr = tm.all_tracks()[0]
        self.assertGreater(tr.speed, 50.0)
        self.assertIn(tr.direction, ("Right", "Up-Right", "Down-Right"))
        self.assertTrue(tr.is_moving(12.0))
        self.assertGreater(tr.vx, 0)

    def test_direction_down_and_left(self):
        tm = TrackManager(motion_threshold=5.0, ema_tau_s=0.1)
        for i in range(8):
            y = 50 + i * 20
            tm.update([det(1, 100, y, 140, y + 60)], now=i * 0.1)
        self.assertEqual(tm.all_tracks()[0].direction, "Down")
        tm.clear()
        for i in range(8):
            x = 300 - i * 20
            tm.update([det(2, x, 100, x + 40, 160)], now=i * 0.1)
        self.assertEqual(tm.all_tracks()[0].direction, "Left")

    def test_missing_track_becomes_lost_then_expires(self):
        tm = TrackManager(forget_timeout_s=0.5)
        tm.update([det(3, 10, 10, 50, 90)], now=0.0)
        self.assertEqual(tm.visible_count, 1)
        tm.update([], now=0.2)
        self.assertEqual(tm.visible_count, 0)
        self.assertEqual(tm.lost_count, 1)
        lost = tm.lost_tracks()[0]
        self.assertFalse(lost.visible)
        self.assertEqual(lost.id, 3)
        # still within timeout
        tm.update([], now=0.45)
        self.assertEqual(len(tm), 1)
        # beyond forget timeout -> forgotten
        tm.update([], now=0.6)
        self.assertEqual(len(tm), 0)
        self.assertEqual(tm.lost_count, 0)

    def test_reacquired_track_becomes_visible_again(self):
        tm = TrackManager(forget_timeout_s=2.0)
        tm.update([det(9, 10, 10, 50, 90)], now=0.0)
        tm.update([], now=0.3)
        self.assertEqual(tm.lost_count, 1)
        tm.update([det(9, 12, 10, 52, 90)], now=0.6)
        self.assertEqual(tm.visible_count, 1)
        self.assertEqual(tm.lost_count, 0)
        self.assertTrue(tm.all_tracks()[0].visible)

    def test_expiry_is_per_track(self):
        tm = TrackManager(forget_timeout_s=1.0)
        tm.update([det(1, 0, 0, 40, 80), det(2, 100, 100, 140, 180)], now=0.0)
        tm.update([det(2, 100, 100, 140, 180)], now=0.6)
        tm.update([], now=1.2)
        self.assertEqual(tm.visible_count, 0)
        # id 1 (last seen 0.0) is past its 1.0 s timeout; id 2 (last seen 0.6) is not
        self.assertEqual([t.id for t in tm.lost_tracks()], [2])
        self.assertEqual(tm.lost_count, 1)
        tm.update([], now=1.7)  # id 2 now past 1.0 s as well
        self.assertEqual(len(tm), 0)

    def test_uid_is_epoch_tagged_and_unique_across_resets(self):
        tm = TrackManager()
        tm.set_epoch(1)
        tm.update([det(1, 0, 0, 40, 80)], now=0.0)
        first_uid = tm.all_tracks()[0].uid
        self.assertEqual(first_uid, 1_000_001)
        tm.set_epoch(2)
        tm.clear()
        tm.update([det(1, 0, 0, 40, 80)], now=0.1)
        second_uid = tm.all_tracks()[0].uid
        self.assertEqual(second_uid, 2_000_001)
        self.assertNotEqual(first_uid, second_uid)

    def test_configure_forget_timeout(self):
        tm = TrackManager(forget_timeout_s=5.0)
        tm.update([det(1, 0, 0, 40, 80)], now=0.0)
        tm.configure(forget_timeout_s=0.3, motion_threshold=20.0)
        tm.update([], now=0.5)
        self.assertEqual(len(tm), 0)

    def test_configure_motion_threshold_reclassifies_direction(self):
        tm = TrackManager(motion_threshold=1000.0)
        for i in range(5):
            tm.update([det(1, 10 + i * 20, 100, 50 + i * 20, 180)], now=i * 0.1)
        self.assertEqual(tm.all_tracks()[0].direction, "Still")
        tm.configure(motion_threshold=10.0)
        self.assertNotEqual(tm.all_tracks()[0].direction, "Still")

    def test_colors_are_deterministic_and_bounded(self):
        self.assertEqual(track_color(5), TRACK_PALETTE[5 % len(TRACK_PALETTE)])
        self.assertEqual(track_color(5), track_color(5 + len(TRACK_PALETTE)))
        for tid in range(0, 50):
            r, g, b = track_color(tid)
            self.assertTrue(all(0 <= c <= 255 for c in (r, g, b)))
        st = TrackState(
            id=3,
            cls_id=0,
            cls_name="person",
            bbox=(0, 0, 1, 1),
            confidence=0.5,
            first_seen=0,
            last_seen=0,
        )
        self.assertEqual(st.color, track_color(3))

    def test_speed_is_smoothed_pixels_per_second(self):
        tm = TrackManager(ema_tau_s=0.25)
        for i in range(10):
            tm.update([det(1, 100 + i * 10, 100, 140 + i * 10, 180)], now=i * 0.1)
        tr = tm.all_tracks()[0]
        # +10 px per 0.1 s = 100 px/s; EMA converges towards ~100
        self.assertGreater(tr.speed, 80.0)
        self.assertLess(tr.speed, 120.0)


if __name__ == "__main__":
    unittest.main()
