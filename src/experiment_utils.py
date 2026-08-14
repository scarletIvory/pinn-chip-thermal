from __future__ import annotations

import os
import threading
import time
from collections.abc import Mapping


def loss_weights_for_epoch(training: Mapping, epoch: int) -> dict[str, float]:
    """Resolve fixed or phased loss weights for a one-based epoch."""
    if epoch < 1:
        raise ValueError("epoch must be one-based")
    weights = {key: float(value) for key, value in training["loss_weights"].items()}
    phases = training.get("loss_weight_schedule", [])
    previous_start = 0
    for phase in phases:
        start = int(phase["start_epoch"])
        if start < 1 or start <= previous_start:
            raise ValueError("loss_weight_schedule start_epoch values must be strictly increasing")
        previous_start = start
        if epoch >= start:
            weights.update({key: float(value) for key, value in phase["weights"].items()})
    return weights


class PeakRSSMonitor:
    """Sample process RSS during a measured region using psutil."""

    def __init__(self, interval_seconds: float = 0.05):
        import psutil

        self._process = psutil.Process(os.getpid())
        self._interval_seconds = interval_seconds
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._peak_bytes = 0

    def _sample(self) -> None:
        while not self._stop.is_set():
            self._peak_bytes = max(self._peak_bytes, self._process.memory_info().rss)
            self._stop.wait(self._interval_seconds)
        self._peak_bytes = max(self._peak_bytes, self._process.memory_info().rss)

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("PeakRSSMonitor already started")
        self._peak_bytes = self._process.memory_info().rss
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def stop(self) -> float:
        if self._thread is None:
            raise RuntimeError("PeakRSSMonitor was not started")
        self._stop.set()
        self._thread.join()
        return self._peak_bytes / (1024.0**2)


def timed_call(function, *args, synchronize=None, **kwargs):
    """Measure a callable after optional device synchronization."""
    if synchronize is not None:
        synchronize()
    started = time.perf_counter()
    result = function(*args, **kwargs)
    if synchronize is not None:
        synchronize()
    return result, time.perf_counter() - started
