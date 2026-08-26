"""Low-overhead performance telemetry shared across AIR Suite."""

from __future__ import annotations

import math
import threading
import time
from collections import defaultdict
from statistics import mean
from typing import Any, DefaultDict, Dict, Iterable, List, Optional, Sequence

from air_core.system_metrics import collect_system_metrics


def _finite(values: Iterable[Any]) -> List[float]:
    result = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            result.append(number)
    return result


def _summary(values: Iterable[Any]) -> Dict[str, float]:
    finite = _finite(values)
    if not finite:
        return {"mean": float("nan"), "minimum": float("nan"), "maximum": float("nan")}
    return {
        "mean": float(mean(finite)),
        "minimum": float(min(finite)),
        "maximum": float(max(finite)),
    }


def shared_depth_value(value: Any) -> Optional[float]:
    """Read a multiprocessing shared value without assuming its exact type."""
    if value is None:
        return None
    try:
        lock = value.get_lock()
    except Exception:
        lock = None
    try:
        if lock is None:
            return float(value.value)
        with lock:
            return float(value.value)
    except Exception:
        return None


class ResourceSampler:
    """Sample GPU, VRAM, CPU, RAM and producer depth in a daemon thread."""

    def __init__(
        self,
        gpu_ids: Sequence[int],
        interval_seconds: float,
        producer_depth: Any = None,
    ) -> None:
        self.gpu_ids = [int(value) for value in gpu_ids]
        self.interval_seconds = max(0.20, float(interval_seconds))
        self.producer_depth = producer_depth
        self.stop_event = threading.Event()
        self.thread: Optional[threading.Thread] = None
        self.scalar: DefaultDict[str, List[float]] = defaultdict(list)
        self.gpu: DefaultDict[str, List[float]] = defaultdict(list)
        self.vram: DefaultDict[str, List[float]] = defaultdict(list)

    def start(self) -> None:
        if self.thread is not None and self.thread.is_alive():
            return
        self.stop_event.clear()
        self.thread = threading.Thread(
            target=self._run,
            name="air-performance-sampler",
            daemon=True,
        )
        self.thread.start()

    def stop(self) -> Dict[str, Any]:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=max(1.0, self.interval_seconds * 3.0))
        return self.summary()

    def _run(self) -> None:
        while not self.stop_event.is_set():
            values = collect_system_metrics(self.gpu_ids)
            for key in ("cpu", "ram"):
                try:
                    number = float(values.get(key))
                except (TypeError, ValueError):
                    continue
                if math.isfinite(number):
                    self.scalar[key].append(number)
            gpu_values = values.get("gpu", {})
            if isinstance(gpu_values, dict):
                for key, value in gpu_values.items():
                    try:
                        number = float(value)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(number):
                        self.gpu[str(key)].append(number)
            vram_values = values.get("vram", {})
            if isinstance(vram_values, dict):
                for key, value in vram_values.items():
                    try:
                        number = float(value)
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(number):
                        self.vram[str(key)].append(number)
            depth = shared_depth_value(self.producer_depth)
            if depth is not None and math.isfinite(depth):
                self.scalar["producer_queue_depth"].append(depth)
            self.stop_event.wait(self.interval_seconds)

    def summary(self) -> Dict[str, Any]:
        gpu_summary = {
            key: _summary(values) for key, values in sorted(self.gpu.items())
        }
        vram_summary = {
            key: _summary(values) for key, values in sorted(self.vram.items())
        }
        gpu_all = [value for values in self.gpu.values() for value in values]
        vram_all = [value for values in self.vram.values() for value in values]
        result: Dict[str, Any] = {
            "gpu_utilization_mean": _summary(gpu_all)["mean"],
            "gpu_utilization_min": _summary(gpu_all)["minimum"],
            "gpu_utilization_max": _summary(gpu_all)["maximum"],
            "vram_used_mean_percent": _summary(vram_all)["mean"],
            "vram_used_peak_percent": _summary(vram_all)["maximum"],
            "cpu_utilization_mean": _summary(self.scalar["cpu"])["mean"],
            "ram_utilization_mean": _summary(self.scalar["ram"])["mean"],
            "producer_queue_depth_mean": _summary(
                self.scalar["producer_queue_depth"]
            )["mean"],
            "producer_queue_depth_peak": _summary(
                self.scalar["producer_queue_depth"]
            )["maximum"],
            "gpu_utilization_per_gpu": gpu_summary,
            "vram_used_per_gpu": vram_summary,
            "resource_samples": max(
                [len(values) for values in self.scalar.values()]
                + [len(values) for values in self.gpu.values()]
                + [0]
            ),
        }
        return result


def loader_queue_depth(iterator: Any) -> Optional[float]:
    """Best-effort prefetch-queue depth for PyTorch DataLoader iterators."""
    queue_object = getattr(iterator, "_data_queue", None)
    if queue_object is None:
        return None
    try:
        return float(queue_object.qsize())
    except Exception:
        return None


def mean_or_nan(values: Iterable[Any]) -> float:
    """Return the finite arithmetic mean or NaN."""
    return _summary(values)["mean"]


def finalize_timing_profile(
    timings: Dict[str, float],
    train_time: float,
) -> Dict[str, float]:
    """Complete a timing profile and calculate unaccounted idle/wait time."""
    result = {key: float(value) for key, value in timings.items()}
    result["train_time"] = float(train_time)
    accounted = sum(
        max(0.0, float(result.get(key, 0.0)))
        for key in (
            "data_loading_time",
            "h2d_transfer_time",
            "forward_time",
            "backward_time",
            "optimizer_time",
        )
    )
    result["idle_wait_time"] = max(0.0, float(train_time) - accounted)
    return result
