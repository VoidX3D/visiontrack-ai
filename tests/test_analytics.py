"""Session analytics: counts, events, history bounds, reset, export."""

from __future__ import annotations

import json
import unittest

from app.analytics import CrossingLine, SessionAnalytics
from app.tracking import TrackState


def make_track(tid, cls="person", bbox=(0, 0, 100, 100), uid=None):
    tr = TrackState(
        id=tid,
        cls_id=0,
        cls_name=cls,
        bbox=bbox,
        confidence=0.9,
        first_seen=0.0,
        last_seen=0.0,
    )
    tr.uid = tid if uid is None else uid
    return tr


def feed(an, tracks, *, now, lost=0, detections=None, latency=10.0, w=1000, h=1000):
    return an.update(
        tracks,
        lost_count=lost,
        detections_count=len(tracks) if detections is None else detections,
        latency_ms=latency,
        now=now,
        frame_w=w,
        frame_h=h,
    )


class SessionAnalyticsTests(unittest.TestCase):
    def test_reset_creates_clean_session(self):
        an = SessionAnalytics()
        an.reset(now=100.0, message="Session started")
        snap = an.snapshot()
        self.assertEqual(snap["visible"], 0)
        self.assertEqual(snap["detections_total"], 0)
        self.assertEqual(snap["unique_tracks"], 0)
        self.assertEqual(snap["frames_processed"], 0)
        self.assertEqual(snap["fps"], 0.0)
        self.assertEqual(snap["history"], [])
        self.assertEqual(len(snap["events"]), 1)
        self.assertEqual(snap["events"][0]["kind"], "system")
        self.assertEqual(snap["events"][0]["message"], "Session started")
        self.assertEqual(snap["elapsed_s"], 0.0)

    def test_counts_current_vs_cumulative(self):
        an = SessionAnalytics()
        an.reset(now=0.0, message=None)
        feed(an, [make_track(1), make_track(2, "car")], now=0.1, latency=10.0)
        feed(an, [make_track(1), make_track(2, "car")], now=0.2, latency=20.0)
        feed(an, [make_track(1)], now=0.3, lost=1, detections=2, latency=30.0)
        snap = an.snapshot()
        self.assertEqual(snap["visible"], 1)  # currently visible only
        self.assertEqual(snap["lost"], 1)
        self.assertEqual(snap["unique_tracks"], 2)  # cumulative distinct IDs
        self.assertEqual(snap["detections_total"], 6)  # 2 + 2 + 2 boxes
        self.assertEqual(snap["frames_processed"], 3)
        self.assertEqual(snap["class_counts"], {"person": 1})
        self.assertAlmostEqual(snap["avg_latency_ms"], 20.0)
        self.assertAlmostEqual(snap["elapsed_s"], 0.3, places=6)

    def test_fps_measured_from_processed_timestamps(self):
        an = SessionAnalytics(fps_window=30)
        an.reset(now=0.0, message=None)
        feed(an, [], now=0.1)
        self.assertEqual(an.snapshot()["fps"], 0.0)  # one frame, no span yet
        feed(an, [], now=0.2)
        self.assertAlmostEqual(an.snapshot()["fps"], 10.0, places=5)
        feed(an, [], now=0.3)
        self.assertAlmostEqual(an.snapshot()["fps"], 10.0, places=5)
        feed(an, [], now=0.4)
        self.assertAlmostEqual(an.snapshot()["fps"], 10.0, places=5)

    def test_latency_is_rolling_average(self):
        an = SessionAnalytics(latency_window=3)
        an.reset(now=0.0, message=None)
        for i, ms in enumerate((10, 20, 30, 40)):
            feed(an, [], now=0.1 * (i + 1), latency=ms)
        # window holds last 3 latencies: (20 + 30 + 40) / 3 = 30
        self.assertAlmostEqual(an.snapshot()["avg_latency_ms"], 30.0)

    def test_unique_tracks_use_uid_across_tracker_resets(self):
        an = SessionAnalytics()
        an.reset(now=0.0, message=None)
        feed(an, [make_track(1, uid=1_000_001)], now=0.1)
        feed(an, [make_track(1, uid=1_000_001)], now=0.2)
        # tracker restarted: ByteTrack reuses ID 1 for a different object
        feed(an, [make_track(1, uid=2_000_001)], now=0.3)
        snap = an.snapshot()
        self.assertEqual(snap["unique_tracks"], 2)
        self.assertEqual(snap["visible"], 1)
        entered = [e for e in snap["events"] if e["kind"] == "track"]
        self.assertEqual(len(entered), 2)
        self.assertTrue(all(e["message"].startswith("ID 1 ") for e in entered))

    def test_new_tracks_generate_enter_events_once(self):
        an = SessionAnalytics()
        an.reset(now=0.0, message=None)
        ev1 = feed(an, [make_track(7, "bicycle")], now=0.1)
        ev2 = feed(an, [make_track(7, "bicycle")], now=0.2)
        self.assertEqual(len(ev1), 1)
        self.assertEqual(ev2, [])
        self.assertEqual(ev1[0]["kind"], "track")
        self.assertEqual(ev1[0]["track_id"], 7)
        self.assertIn("bicycle", ev1[0]["message"])
        self.assertEqual(
            set(ev1[0]), {"seq", "epoch", "clock", "kind", "message", "track_id"}
        )

    def test_crossing_through_analytics(self):
        an = SessionAnalytics(CrossingLine("horizontal", 0.5))
        an.reset(now=0.0, message=None)
        feed(an, [make_track(1, bbox=(450, 50, 550, 150))], now=0.1)  # above (cy=0.1)
        events = feed(an, [make_track(1, bbox=(450, 850, 550, 950))], now=0.2)  # below
        cross_events = [e for e in events if e["kind"] == "cross"]
        self.assertEqual(len(cross_events), 1)
        self.assertIn("down", cross_events[0]["message"])
        self.assertIn("ID 1", cross_events[0]["message"])
        snap = an.snapshot()
        self.assertEqual(snap["crossing"]["down"], 1)
        self.assertEqual(snap["crossing"]["total"], 1)
        self.assertEqual(snap["crossing"]["enabled"], True)

    def test_update_crossing_can_be_disabled(self):
        an = SessionAnalytics(CrossingLine("horizontal", 0.5))
        an.reset(now=0.0, message=None)
        an.update(
            [make_track(1, bbox=(450, 50, 550, 150))],
            lost_count=0,
            detections_count=1,
            latency_ms=5,
            now=0.1,
            frame_w=1000,
            frame_h=1000,
            update_crossing=False,
        )
        an.update(
            [make_track(1, bbox=(450, 850, 550, 950))],
            lost_count=0,
            detections_count=1,
            latency_ms=5,
            now=0.2,
            frame_w=1000,
            frame_h=1000,
            update_crossing=False,
        )
        self.assertEqual(an.snapshot()["crossing"]["total"], 0)

    def test_configure_crossing_resets_counts_when_changed(self):
        an = SessionAnalytics(CrossingLine("horizontal", 0.5))
        an.reset(now=0.0, message=None)
        an.crossing.update(1, 0.5, 0.1, 1.0)
        an.crossing.update(1, 0.5, 0.9, 2.0)
        self.assertEqual(an.crossing.total, 1)
        self.assertFalse(an.configure_crossing(orientation="horizontal", position=0.5))
        self.assertEqual(an.crossing.total, 1)
        self.assertTrue(an.configure_crossing(orientation="vertical"))
        self.assertEqual(an.crossing.total, 0)
        self.assertEqual(an.snapshot()["crossing"]["orientation"], "vertical")

    def test_event_log_is_bounded_and_newest_first_in_snapshot(self):
        an = SessionAnalytics(max_events=5)
        an.reset(now=0.0, message="start")  # event 1
        for i in range(10):
            an.add_event("system", f"note {i}")
        snap = an.snapshot()
        self.assertEqual(len(snap["events"]), 5)  # kept only the latest 5
        self.assertEqual(snap["events"][0]["message"], "note 9")  # newest first
        self.assertEqual(snap["events"][-1]["message"], "note 5")
        seqs = [e["seq"] for e in snap["events"]]
        self.assertEqual(seqs, sorted(seqs, reverse=True))
        self.assertEqual(snap["event_seq"], 11)

    def test_history_is_bounded(self):
        an = SessionAnalytics(sample_interval_s=0.25, max_samples=4)
        an.reset(now=0.0, message=None)
        for i in range(30):
            feed(an, [make_track(1)] if i % 2 else [], now=0.1 * (i + 1))
        snap = an.snapshot()
        self.assertLessEqual(len(snap["history"]), 4)
        self.assertGreaterEqual(len(snap["history"]), 2)
        elapsed = [row[0] for row in snap["history"]]
        self.assertEqual(elapsed, sorted(elapsed))
        # sample_seq counts every sample taken; the stored history stays bounded
        self.assertGreaterEqual(snap["sample_seq"], len(snap["history"]))
        self.assertGreater(snap["sample_seq"], 4)

    def test_reset_clears_everything(self):
        an = SessionAnalytics()
        an.reset(now=0.0)
        feed(an, [make_track(1)], now=0.5, latency=50)
        an.add_event("system", "custom")
        self.assertGreater(an.snapshot()["detections_total"], 0)
        an.reset(now=10.0, message="Session stats reset")
        snap = an.snapshot()
        self.assertEqual(snap["visible"], 0)
        self.assertEqual(snap["detections_total"], 0)
        self.assertEqual(snap["unique_tracks"], 0)
        self.assertEqual(snap["crossing"]["total"], 0)
        self.assertEqual(snap["elapsed_s"], 0.0)
        self.assertEqual(snap["events"][0]["message"], "Session stats reset")
        self.assertEqual(snap["fps"], 0.0)

    def test_export_snapshot_is_json_serialisable(self):
        an = SessionAnalytics(CrossingLine("horizontal", 0.5))
        an.reset(now=0.0, message=None)
        feed(an, [make_track(1, bbox=(450, 50, 550, 150))], now=0.1, latency=12)
        feed(an, [make_track(1, bbox=(450, 850, 550, 950))], now=1.0, latency=14)
        data = an.export_snapshot()
        text = json.dumps(data)  # must not raise
        self.assertIn("line_crossing", text)
        self.assertEqual(data["frames_processed"], 2)
        self.assertEqual(data["unique_tracks"], 1)
        self.assertEqual(data["objects_visible_now"], 1)
        self.assertEqual(data["objects_by_class_now"], {"person": 1})
        self.assertEqual(data["line_crossing"]["down"], 1)
        self.assertEqual(data["detection_events_total"], 2)
        self.assertEqual(len(data["history"]), 2)
        self.assertEqual(set(data["history"][0]), {"elapsed_s", "objects_visible"})
        # exported events are chronological (oldest first)
        seqs = [e["seq"] for e in data["events"]]
        self.assertEqual(seqs, sorted(seqs))
        self.assertTrue(all(isinstance(n, str) and n for n in data["notes"]))
        for key in (
            "generated_at",
            "session_started_at",
            "elapsed_s",
            "fps",
            "avg_latency_ms",
        ):
            self.assertIn(key, data)


if __name__ == "__main__":
    unittest.main()
