#!/usr/bin/env python3
"""Fixed-FPS stream simulation helpers for dataset replay benchmarks."""

from __future__ import annotations

import statistics
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Callable, Deque, Dict, Iterable, List, Optional


DROP_POLICY = "drop_oldest_keep_latest"


@dataclass
class StreamFrame:
    index: int
    payload: Any
    produced_at: float


@dataclass
class StreamMetrics:
    target_fps: float
    input_frames: int = 0
    processed_frames: int = 0
    dropped_frames: int = 0
    producer_elapsed_sec: float = 0.0
    consumer_elapsed_sec: float = 0.0
    latency_ms: List[float] = field(default_factory=list)
    max_queue_depth: int = 0
    final_queue_depth: int = 0


class LatestFrameQueue:
    """A bounded thread-safe queue that keeps the newest frames under pressure."""

    def __init__(self, max_size: int):
        if max_size <= 0:
            raise ValueError("max_size must be > 0")
        self.max_size = max_size
        self._items: Deque[Any] = deque()
        self._condition = threading.Condition()
        self._closed = False
        self._dropped_frames = 0
        self._max_depth = 0

    @property
    def dropped_frames(self) -> int:
        return self._dropped_frames

    @property
    def max_depth(self) -> int:
        return self._max_depth

    @property
    def depth(self) -> int:
        with self._condition:
            return len(self._items)

    def push(self, item: Any) -> bool:
        """Push an item; return False when the oldest item had to be dropped."""
        with self._condition:
            if self._closed:
                raise RuntimeError("cannot push to a closed queue")

            kept_without_drop = True
            if len(self._items) >= self.max_size:
                # Real-time detection should prefer the latest frame over stale backlog.
                self._items.popleft()
                self._dropped_frames += 1
                kept_without_drop = False

            self._items.append(item)
            self._max_depth = max(self._max_depth, len(self._items))
            self._condition.notify()
            return kept_without_drop

    def pop(self, timeout: Optional[float] = 0.0) -> Optional[Any]:
        with self._condition:
            if timeout is None:
                while not self._items and not self._closed:
                    self._condition.wait()
            elif not self._items and not self._closed:
                self._condition.wait(timeout=timeout)

            if not self._items:
                return None
            return self._items.popleft()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify_all()


def _percentile(values: List[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    rank = (len(ordered) - 1) * percentile
    lower = int(rank)
    upper = min(lower + 1, len(ordered) - 1)
    weight = rank - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize_stream_metrics(
    metrics: StreamMetrics, keep_up_ratio: float = 0.99
) -> Dict[str, Any]:
    producer_elapsed = max(metrics.producer_elapsed_sec, 1e-9)
    consumer_elapsed = max(metrics.consumer_elapsed_sec, 1e-9)
    input_fps = metrics.input_frames / producer_elapsed
    processed_fps = metrics.processed_frames / consumer_elapsed
    drop_rate = (
        metrics.dropped_frames / float(metrics.input_frames)
        if metrics.input_frames > 0
        else 0.0
    )

    can_keep_up = (
        metrics.input_frames > 0
        and metrics.dropped_frames == 0
        and metrics.processed_frames == metrics.input_frames
        and processed_fps >= metrics.target_fps * keep_up_ratio
    )

    return {
        "target_fps": metrics.target_fps,
        "input_frames": metrics.input_frames,
        "processed_frames": metrics.processed_frames,
        "dropped_frames": metrics.dropped_frames,
        "drop_rate": drop_rate,
        "input_fps": input_fps,
        "processed_fps": processed_fps,
        "mean_latency_ms": (
            statistics.fmean(metrics.latency_ms) if metrics.latency_ms else 0.0
        ),
        "p50_latency_ms": _percentile(metrics.latency_ms, 0.50),
        "p95_latency_ms": _percentile(metrics.latency_ms, 0.95),
        "p99_latency_ms": _percentile(metrics.latency_ms, 0.99),
        "max_queue_depth": metrics.max_queue_depth,
        "final_queue_depth": metrics.final_queue_depth,
        "drop_policy": DROP_POLICY,
        "can_keep_up": can_keep_up,
    }


def run_fixed_fps_stream(
    frames: Iterable[Any],
    process_frame: Callable[[StreamFrame], Any],
    target_fps: float,
    stream_frames: int,
    queue_size: int = 8,
) -> StreamMetrics:
    if target_fps <= 0:
        raise ValueError("target_fps must be > 0")
    if stream_frames <= 0:
        raise ValueError("stream_frames must be > 0")

    frame_pool = list(frames)
    if not frame_pool:
        raise ValueError("frames must not be empty")

    queue = LatestFrameQueue(queue_size)
    metrics = StreamMetrics(target_fps=target_fps)
    interval = 1.0 / target_fps
    consumer_started_at = 0.0
    consumer_finished_at = 0.0
    producer_started_at = 0.0
    producer_finished_at = 0.0

    def producer() -> None:
        nonlocal producer_started_at, producer_finished_at
        producer_started_at = time.perf_counter()
        for index in range(stream_frames):
            scheduled_at = producer_started_at + index * interval
            now = time.perf_counter()
            if scheduled_at > now:
                time.sleep(scheduled_at - now)

            produced_at = time.perf_counter()
            payload = frame_pool[index % len(frame_pool)]
            queue.push(StreamFrame(index=index, payload=payload, produced_at=produced_at))
            metrics.input_frames += 1

        producer_finished_at = time.perf_counter()
        queue.close()

    def consumer() -> None:
        nonlocal consumer_started_at, consumer_finished_at
        consumer_started_at = time.perf_counter()
        while True:
            frame = queue.pop(timeout=None)
            if frame is None:
                break
            process_frame(frame)
            finished_at = time.perf_counter()
            metrics.processed_frames += 1
            metrics.latency_ms.append((finished_at - frame.produced_at) * 1000.0)
        consumer_finished_at = time.perf_counter()

    consumer_thread = threading.Thread(target=consumer, name="stream-consumer")
    producer_thread = threading.Thread(target=producer, name="stream-producer")

    consumer_thread.start()
    producer_thread.start()
    producer_thread.join()
    consumer_thread.join()

    metrics.dropped_frames = queue.dropped_frames
    metrics.max_queue_depth = queue.max_depth
    metrics.final_queue_depth = queue.depth
    metrics.producer_elapsed_sec = producer_finished_at - producer_started_at
    metrics.consumer_elapsed_sec = consumer_finished_at - consumer_started_at
    return metrics
