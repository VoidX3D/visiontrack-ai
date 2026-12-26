"""Bounded, time-limited motion trail history tests."""

from __future__ import annotations

import unittest

from app.tracking import TrailStore


class TrailStoreTests(unittest.TestCase):
    def test_trail_records_points_and_requires_two_to_draw(self):
        ts = TrailStore(max_points=10, max_age_s=2.0)
        ts.add(1, 10.0, 20.0, 0.0)
        self.assertEqual(ts.snapshot(0.0), {})
        ts.add(1, 12.0, 22.0, 0.1)
        snap = ts.snapshot(0.1)
        self.assertIn(1, snap)
        self.assertEqual(len(snap[1]), 2)
        self.assertEqual(snap[1][0], (10.0, 20.0, 0.0))

    def test_point_count_is_bounded(self):
        ts = TrailStore(max_points=5, max_age_s=10.0)
        for i in range(20):
            ts.add(3, float(i), float(i), i * 0.01)
        pts = ts.points_for(3)
        self.assertEqual(len(pts), 5)
        self.assertEqual(pts[-1], (19.0, 19.0, 0.19))
        self.assertLessEqual(ts.total_points(), 5)

    def test_old_points_expire(self):
        ts = TrailStore(max_points=50, max_age_s=1.0)
        ts.add(1, 0, 0, 0.0)
        ts.add(1, 1, 0, 0.4)
        ts.add(1, 2, 0, 0.8)
        # at t=1.6 the points at 0.0 and 0.4 are stale (cutoff 0.6)
        snap = ts.snapshot(1.6)
        # only one fresh point remains -> not enough to draw a trail
        self.assertNotIn(1, snap)
        self.assertEqual(ts.points_for(1), [(2.0, 0.0, 0.8)])

    def test_long_gap_resets_trail(self):
        ts = TrailStore(max_points=50, max_age_s=10.0, gap_reset_s=0.7)
        ts.add(2, 0, 0, 0.0)
        ts.add(2, 1, 0, 0.2)
        ts.add(2, 50, 50, 2.5)  # gap of 2.3 s > 0.7 s
        pts = ts.points_for(2)
        self.assertEqual(pts, [(50.0, 50.0, 2.5)])

    def test_prune_removes_stale_and_unkept_trails(self):
        ts = TrailStore(max_points=20, max_age_s=1.0)
        ts.add(1, 0, 0, 0.0)
        ts.add(1, 1, 0, 0.1)
        ts.add(2, 5, 5, 0.0)
        ts.add(2, 6, 5, 0.1)
        ts.add(3, 9, 9, 0.9)
        ts.prune(0.3, keep_ids={1, 2})
        self.assertEqual(set(ts.snapshot(0.3)), {1, 2})
        self.assertEqual(len(ts.points_for(3)), 0)
        ts.prune(5.0)
        self.assertEqual(ts.total_points(), 0)
        self.assertEqual(len(ts), 0)

    def test_configure_shrinks_max_points(self):
        ts = TrailStore(max_points=20, max_age_s=10.0)
        for i in range(15):
            ts.add(4, float(i), 0.0, i * 0.01)
        self.assertEqual(len(ts.points_for(4)), 15)
        ts.configure(max_points=6)
        pts = ts.points_for(4)
        self.assertEqual(len(pts), 6)
        self.assertEqual(pts[-1][0], 14.0)  # newest points kept
        ts.add(4, 20.0, 0.0, 0.2)
        self.assertEqual(len(ts.points_for(4)), 6)

    def test_configure_grows_max_points(self):
        ts = TrailStore(max_points=4, max_age_s=10.0)
        for i in range(10):
            ts.add(4, float(i), 0.0, i * 0.01)
        ts.configure(max_points=8)
        self.assertEqual(len(ts.points_for(4)), 4)
        for i in range(10, 20):
            ts.add(4, float(i), 0.0, i * 0.01)
        self.assertEqual(len(ts.points_for(4)), 8)

    def test_configure_max_age_prunes(self):
        ts = TrailStore(max_points=20, max_age_s=5.0)
        ts.add(1, 0, 0, 0.0)
        ts.add(1, 1, 0, 0.5)
        ts.configure(max_age_s=0.2)
        # point at t=0.0 is older than 0.2 s relative to the latest point (0.5)
        self.assertEqual(ts.points_for(1), [(1.0, 0.0, 0.5)])
        ts.configure(max_age_s=0.05)
        ts.prune(1.0)
        self.assertEqual(ts.total_points(), 0)

    def test_many_tracks_are_bounded(self):
        ts = TrailStore(max_points=5, max_age_s=10.0, max_tracks=16)
        for tid in range(40):
            ts.add(tid, float(tid), 0.0, tid * 0.01)
        self.assertLessEqual(len(ts), 16)
        self.assertIn(39, ts._trails)  # most recent survives

    def test_clear(self):
        ts = TrailStore()
        ts.add(1, 0, 0, 0.0)
        ts.add(1, 1, 0, 0.1)
        ts.clear()
        self.assertEqual(len(ts), 0)
        self.assertEqual(ts.total_points(), 0)
        self.assertEqual(ts.snapshot(1.0), {})

    def test_snapshot_returns_copies(self):
        ts = TrailStore(max_points=10, max_age_s=10.0)
        ts.add(1, 0, 0, 0.0)
        ts.add(1, 1, 1, 0.1)
        snap = ts.snapshot(0.1)
        snap[1].clear()
        self.assertEqual(len(ts.points_for(1)), 2)


if __name__ == "__main__":
    unittest.main()
