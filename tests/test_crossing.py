"""Virtual-line directional counting with hysteresis."""

from __future__ import annotations

import unittest

from app.analytics import CrossingLine


class CrossingLineTests(unittest.TestCase):
    def test_first_observation_never_counts(self):
        line = CrossingLine(orientation="horizontal", position=0.55)
        self.assertIsNone(line.update(1, 0.5, 0.2, now=0.0))
        self.assertEqual(line.total, 0)

    def test_horizontal_down_and_up(self):
        line = CrossingLine("horizontal", 0.55)
        line.update(1, 0.5, 0.2, 1.0)
        self.assertEqual(line.update(1, 0.5, 0.9, 2.0), "down")
        self.assertEqual(line.counts["down"], 1)
        self.assertEqual(line.total, 1)
        # crossing back the other way
        self.assertEqual(line.update(1, 0.5, 0.2, 3.0), "up")
        self.assertEqual(line.counts["up"], 1)
        self.assertEqual(line.total, 2)
        # staying on the same side does not add counts
        self.assertIsNone(line.update(1, 0.5, 0.1, 4.0))
        self.assertEqual(line.total, 2)

    def test_dead_band_prevents_jitter_double_counts(self):
        line = CrossingLine("horizontal", 0.5, hysteresis=0.02)
        line.update(1, 0.5, 0.2, 0.0)  # confirmed above
        # wobble inside the dead band around the line
        for i, y in enumerate((0.49, 0.51, 0.495, 0.505, 0.5)):
            self.assertIsNone(line.update(1, 0.5, y, 1.0 + i * 0.1))
        self.assertEqual(line.total, 0)
        # returning fully to the original side still counts nothing
        self.assertIsNone(line.update(1, 0.5, 0.2, 2.0))
        self.assertEqual(line.total, 0)
        # actually crossing confirms one count only
        self.assertEqual(line.update(1, 0.5, 0.7, 3.0), "down")
        self.assertEqual(line.total, 1)

    def test_hysteresis_boundary(self):
        line = CrossingLine("horizontal", 0.5, hysteresis=0.05)
        line.update(1, 0.5, 0.2, 0.0)
        # just inside the dead band around the line (|d| < 0.05)
        self.assertIsNone(line.update(1, 0.5, 0.54, 0.1))
        self.assertIsNone(line.update(1, 0.5, 0.2, 0.2))
        self.assertEqual(line.total, 0)
        # just outside the dead band confirms the opposite side
        self.assertEqual(line.update(1, 0.5, 0.56, 0.3), "down")
        self.assertEqual(line.total, 1)

    def test_track_starting_inside_band_needs_confirmation(self):
        line = CrossingLine("horizontal", 0.5, hysteresis=0.01)
        self.assertIsNone(line.update(1, 0.5, 0.5, 0.0))
        # leaving the band sets the first confirmed side but doesn't count
        self.assertIsNone(line.update(1, 0.5, 0.8, 0.1))
        self.assertEqual(line.total, 0)
        self.assertEqual(line.update(1, 0.5, 0.1, 0.2), "up")
        self.assertEqual(line.total, 1)

    def test_vertical_left_and_right(self):
        line = CrossingLine("vertical", 0.5)
        line.update(2, 0.1, 0.5, 0.0)
        self.assertEqual(line.update(2, 0.9, 0.5, 1.0), "right")
        self.assertEqual(line.update(2, 0.1, 0.5, 2.0), "left")
        self.assertEqual(line.counts["right"], 1)
        self.assertEqual(line.counts["left"], 1)
        self.assertEqual(line.counts["up"], 0)
        self.assertEqual(line.counts["down"], 0)

    def test_tracks_are_counted_independently(self):
        line = CrossingLine("horizontal", 0.5)
        line.update(1, 0.2, 0.1, 0.0)
        line.update(2, 0.8, 0.9, 0.0)
        self.assertEqual(line.update(1, 0.2, 0.9, 1.0), "down")
        self.assertEqual(line.update(2, 0.8, 0.1, 1.0), "up")
        self.assertEqual(line.counts["down"], 1)
        self.assertEqual(line.counts["up"], 1)
        self.assertEqual(line.total, 2)

    def test_stale_track_state_is_pruned(self):
        line = CrossingLine("horizontal", 0.5, presence_timeout_s=4.0)
        line.update(1, 0.5, 0.1, 0.0)
        # after the presence timeout Track 1 is treated as a new object
        self.assertIsNone(line.update(1, 0.5, 0.9, 10.0))
        self.assertEqual(line.total, 0)
        # and now a crossing back counts
        self.assertEqual(line.update(1, 0.5, 0.1, 11.0), "up")

    def test_reset_and_reset_state(self):
        line = CrossingLine("horizontal", 0.5)
        line.update(1, 0.5, 0.1, 0.0)
        line.update(1, 0.5, 0.9, 1.0)
        self.assertEqual(line.total, 1)
        line.reset_state()  # forget sides, keep counts
        self.assertEqual(line.total, 1)
        self.assertIsNone(line.update(1, 0.5, 0.1, 2.0))  # first obs again
        self.assertEqual(line.total, 1)
        line.reset()
        self.assertEqual(line.total, 0)
        self.assertEqual(line.counts, {"up": 0, "down": 0, "left": 0, "right": 0})

    def test_configure_changed_geometry_resets_counts(self):
        line = CrossingLine("horizontal", 0.5)
        line.update(1, 0.5, 0.1, 0.0)
        line.update(1, 0.5, 0.9, 1.0)
        self.assertEqual(line.total, 1)
        self.assertFalse(line.configure(orientation="horizontal", position=0.5))
        self.assertEqual(line.total, 1)  # unchanged -> counts kept
        self.assertTrue(line.configure(orientation="vertical"))
        self.assertEqual(line.orientation, "vertical")
        self.assertEqual(line.total, 0)
        line.update(1, 0.1, 0.5, 2.0)
        line.update(1, 0.9, 0.5, 3.0)
        self.assertEqual(line.counts["right"], 1)
        self.assertTrue(line.configure(position=0.3))
        self.assertEqual(line.total, 0)
        self.assertFalse(line.configure(orientation="bogus"))
        self.assertEqual(line.orientation, "vertical")

    def test_counts_snapshot_shape(self):
        line = CrossingLine("vertical", 0.4)
        snap = line.counts_snapshot()
        self.assertEqual(
            set(snap),
            {
                "enabled",
                "orientation",
                "position",
                "up",
                "down",
                "left",
                "right",
                "total",
            },
        )
        self.assertEqual(snap["orientation"], "vertical")
        self.assertAlmostEqual(snap["position"], 0.4)
        self.assertEqual(snap["total"], 0)


if __name__ == "__main__":
    unittest.main()
