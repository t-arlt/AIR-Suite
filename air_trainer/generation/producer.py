"""Asynchronous multi-process generator pool for CPU-side data creation."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import queue
import random
import time
import traceback
import threading
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np

from air_trainer.core.dataset_index import next_sample_index
from air_trainer.core.messages import safe_queue_put
from air_trainer.core.plugin_registry import PluginRecord, import_plugin_module


@dataclass(frozen=True)
class GeneratedSeries:
    """Completion notification for one generated series or volume."""

    sample_index: int
    saved_images: int
    cycle: int
    worker_id: int = 0
    generation_seconds: float = 0.0
    error: str = ""


def load_policy(path: str) -> Dict[str, Any]:
    """Load an optional generator feedback policy."""
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


class CombinedStopEvent:
    """Expose two process events through one Event-compatible interface."""

    def __init__(self, global_event: Any, local_event: Any) -> None:
        self.global_event = global_event
        self.local_event = local_event

    def is_set(self) -> bool:
        return bool(self.global_event.is_set() or self.local_event.is_set())


def _read_shared_integer(value: Any) -> int:
    try:
        with value.get_lock():
            return int(value.value)
    except Exception:
        try:
            return int(value.value)
        except Exception:
            return 0


def _set_shared_integer(value: Any, number: int) -> None:
    try:
        with value.get_lock():
            value.value = int(number)
    except Exception:
        try:
            value.value = int(number)
        except Exception:
            pass


def _increment_shared_integer(value: Any, delta: int) -> None:
    try:
        with value.get_lock():
            value.value = max(0, int(value.value) + int(delta))
    except Exception:
        pass


def _put_notification(
    output_queue: Any,
    notification: GeneratedSeries,
    stop_event: CombinedStopEvent,
    wait_seconds: float,
    queue_depth: Any,
) -> None:
    while not stop_event.is_set():
        try:
            output_queue.put(notification, timeout=wait_seconds)
            _increment_shared_integer(queue_depth, 1)
            return
        except queue.Full:
            continue


def generator_worker_process_entry(
    payload: Dict[str, Any],
    global_stop_event: Any,
    local_stop_event: Any,
    cycle_value: Any,
    notification_queue: Any,
    queue_depth: Any,
    message_queue: Any,
) -> None:
    """Generate independent training series in one CPU worker process."""
    worker_id = int(payload["worker_id"])
    worker_count = max(1, int(payload["worker_count"]))
    logical_cores = max(1, os.cpu_count() or 1)
    threads_per_worker = max(1, logical_cores // worker_count)
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ["NUMBA_NUM_THREADS"] = str(threads_per_worker)
    combined_stop = CombinedStopEvent(global_stop_event, local_stop_event)
    plugin = PluginRecord.from_dict(payload["plugin"])
    parameters = payload["parameters"]
    dataset_paths = payload["dataset_paths"]
    output_paths = payload["output_paths"]
    wait_seconds = max(0.05, float(payload["wait_seconds"]))
    seed = int(payload["seed"]) + worker_id * 100003
    random.seed(seed)
    np.random.seed(seed % (2**32 - 1))

    def log(message: str) -> None:
        safe_queue_put(
            message_queue,
            ("log", f"Generator worker {worker_id + 1}: {message}"),
        )

    try:
        module = import_plugin_module(
            plugin.path,
            f"generator_runtime_{worker_id}",
        )
        generator_class = getattr(module, "Generator")
        backend = generator_class(parameters)
    except Exception:
        error = traceback.format_exc()
        _put_notification(
            notification_queue,
            GeneratedSeries(0, 0, 0, worker_id=worker_id, error=error),
            combined_stop,
            wait_seconds,
            queue_depth,
        )
        log(f"Generator could not be initialized:\n{error}")
        local_stop_event.set()
        return

    sample_index = int(payload["start_sample_index"]) + worker_id
    policy_path = os.path.join(
        output_paths["logs"],
        "generation_policy.json",
    )
    log(
        f"active with {threads_per_worker} Numba thread(s): "
        f"{plugin.display_name}."
    )
    while not combined_stop.is_set():
        cycle = _read_shared_integer(cycle_value) + 1
        policy = load_policy(policy_path)
        started = time.perf_counter()
        try:
            saved = backend.generate_series(
                dataset_paths,
                sample_index,
                cycle,
                policy,
                combined_stop,
                log,
            )
        except Exception:
            error = traceback.format_exc()
            _put_notification(
                notification_queue,
                GeneratedSeries(
                    sample_index,
                    0,
                    cycle,
                    worker_id=worker_id,
                    generation_seconds=time.perf_counter() - started,
                    error=error,
                ),
                combined_stop,
                wait_seconds,
                queue_depth,
            )
            log(f"Generator error:\n{error}")
            local_stop_event.set()
            break
        if combined_stop.is_set():
            break
        elapsed = time.perf_counter() - started
        _put_notification(
            notification_queue,
            GeneratedSeries(
                sample_index,
                int(saved),
                cycle,
                worker_id=worker_id,
                generation_seconds=elapsed,
            ),
            combined_stop,
            wait_seconds,
            queue_depth,
        )
        log(
            f"series {sample_index} completed: {saved} images in "
            f"{elapsed:.1f} s."
        )
        sample_index += worker_count


class GeneratorPool:
    """Manage several independent CPU generator worker processes."""

    def __init__(
        self,
        plugin: PluginRecord,
        parameters: Dict[str, Any],
        dataset_paths: Dict[str, str],
        output_paths: Dict[str, str],
        configuration: Dict[str, Any],
        global_stop_event: Any,
        message_queue: Any,
    ) -> None:
        self.plugin = plugin
        self.parameters = parameters
        self.dataset_paths = dataset_paths
        self.output_paths = output_paths
        self.configuration = configuration
        self.global_stop_event = global_stop_event
        self.message_queue = message_queue
        self.context = mp.get_context("spawn")
        self.worker_stop_event = self.context.Event()
        self.local_stop_event = self.context.Event()
        self.cycle_value = self.context.Value("i", 0)
        self.queue_depth = self.context.Value("i", 0)
        queue_size = max(1, int(configuration["generator"]["queue_size"]))
        self.notification_queue = self.context.Queue(maxsize=queue_size)
        self.worker_message_queue = self.context.Queue()
        self.relay_stop_event = threading.Event()
        self.relay_thread: Optional[threading.Thread] = None
        self.processes: List[Any] = []
        self.worker_count = max(
            1,
            int(configuration["generator"].get("num_workers_gen", 4)),
        )
        self.start_sample_index = next_sample_index(dataset_paths["images"])

    def _relay_messages(self) -> None:
        """Forward worker-process messages to the controller queue."""
        while not self.relay_stop_event.is_set():
            try:
                message = self.worker_message_queue.get(timeout=0.10)
            except queue.Empty:
                continue
            except Exception:
                break
            safe_queue_put(self.message_queue, message)
        while True:
            try:
                message = self.worker_message_queue.get_nowait()
            except queue.Empty:
                break
            except Exception:
                break
            safe_queue_put(self.message_queue, message)

    def start(self) -> None:
        """Start all configured generator processes."""
        if self.processes:
            return
        self.relay_stop_event.clear()
        self.relay_thread = threading.Thread(
            target=self._relay_messages,
            name="generator-message-relay",
            daemon=True,
        )
        self.relay_thread.start()
        wait_seconds = max(
            0.05,
            float(self.configuration["generator"]["wait_seconds"]),
        )
        seed = int(self.configuration["application"].get("seed", 42))
        for worker_id in range(self.worker_count):
            payload = {
                "worker_id": worker_id,
                "worker_count": self.worker_count,
                "plugin": self.plugin.to_dict(),
                "parameters": self.parameters,
                "dataset_paths": self.dataset_paths,
                "output_paths": self.output_paths,
                "wait_seconds": wait_seconds,
                "seed": seed,
                "start_sample_index": self.start_sample_index,
            }
            process = self.context.Process(
                target=generator_worker_process_entry,
                args=(
                    payload,
                    self.worker_stop_event,
                    self.local_stop_event,
                    self.cycle_value,
                    self.notification_queue,
                    self.queue_depth,
                    self.worker_message_queue,
                ),
                name=f"generator-{self.plugin.name}-{worker_id}",
            )
            process.start()
            self.processes.append(process)
        safe_queue_put(
            self.message_queue,
            (
                "log",
                f"Started {self.worker_count} CPU generator worker(s) for "
                f"{self.plugin.display_name}.",
            ),
        )

    def request_stop(self) -> None:
        """Request an orderly stop at the next plug-in safe point."""
        self.worker_stop_event.set()
        self.local_stop_event.set()

    def set_cycle(self, cycle: int) -> None:
        """Update cycle metadata used by newly generated series."""
        _set_shared_integer(self.cycle_value, cycle)

    def mark_notification_consumed(self) -> None:
        """Decrease the shared producer-queue depth after one get()."""
        _increment_shared_integer(self.queue_depth, -1)

    def join(self, timeout: float) -> None:
        """Join workers and terminate only processes that fail to exit."""
        deadline = time.monotonic() + max(0.5, float(timeout))
        for process in self.processes:
            remaining = max(0.0, deadline - time.monotonic())
            process.join(timeout=remaining)
        for process in self.processes:
            if process.is_alive():
                process.terminate()
                process.join(timeout=5.0)
            try:
                process.close()
            except Exception:
                pass
        self.processes.clear()

    def close(self) -> None:
        """Close multiprocessing queue and relay resources."""
        self.relay_stop_event.set()
        if self.relay_thread is not None:
            self.relay_thread.join(timeout=2.0)
        self.relay_thread = None
        for queue_object in (
            self.notification_queue,
            self.worker_message_queue,
        ):
            try:
                queue_object.cancel_join_thread()
                queue_object.close()
            except Exception:
                pass
