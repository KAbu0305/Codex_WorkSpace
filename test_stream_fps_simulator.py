import math
import unittest

from stream_fps_simulator import (
    LatestFrameQueue,
    StreamMetrics,
    summarize_stream_metrics,
)


class StreamFpsSimulatorTests(unittest.TestCase):
    def test_latest_frame_queue_drops_oldest_frame_when_full(self):
        queue = LatestFrameQueue(max_size=2)

        self.assertTrue(queue.push("frame-1"))
        self.assertTrue(queue.push("frame-2"))
        self.assertFalse(queue.push("frame-3"))

        self.assertEqual(queue.dropped_frames, 1)
        self.assertEqual(queue.max_depth, 2)
        self.assertEqual(queue.pop(), "frame-2")
        self.assertEqual(queue.pop(), "frame-3")
        self.assertIsNone(queue.pop())

    def test_summary_marks_stream_as_keeping_up_without_drops_or_backlog(self):
        metrics = StreamMetrics(
            target_fps=30.0,
            input_frames=300,
            processed_frames=300,
            dropped_frames=0,
            producer_elapsed_sec=10.0,
            consumer_elapsed_sec=10.0,
            latency_ms=[20.0, 25.0, 30.0],
            max_queue_depth=1,
            final_queue_depth=0,
        )

        summary = summarize_stream_metrics(metrics)

        self.assertTrue(summary["can_keep_up"])
        self.assertTrue(math.isclose(summary["processed_fps"], 30.0))
        self.assertEqual(summary["drop_policy"], "drop_oldest_keep_latest")

    def test_summary_marks_stream_as_not_keeping_up_when_frames_are_dropped(self):
        metrics = StreamMetrics(
            target_fps=30.0,
            input_frames=300,
            processed_frames=240,
            dropped_frames=60,
            producer_elapsed_sec=10.0,
            consumer_elapsed_sec=10.0,
            latency_ms=[40.0, 80.0, 120.0],
            max_queue_depth=8,
            final_queue_depth=0,
        )

        summary = summarize_stream_metrics(metrics)

        self.assertFalse(summary["can_keep_up"])
        self.assertTrue(math.isclose(summary["drop_rate"], 0.2))


if __name__ == "__main__":
    unittest.main()
