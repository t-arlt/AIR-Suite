"""Asynchronous generator producer running beside CUDA training workers."""

from __future__ import annotations

import json
import os
import queue
import threading
import time
import traceback
from dataclasses import dataclass
from typing import Any, Dict

from air_trainer.core.dataset_index import next_sample_index
from air_trainer.core.messages import safe_queue_put
from air_trainer.core.plugin_registry import PluginRecord, import_plugin_module


@dataclass(frozen=True)
class GeneratedSeries:
    """Completion notification for one generated series or volume."""

    sample_index: int
    saved_images: int
    cycle: int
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


class GeneratorProducer(threading.Thread):
    """Create training series continuously in a dedicated CPU thread."""

    def __init__(
        self,
        plugin: PluginRecord,
        parameters: Dict[str, Any],
        dataset_paths: Dict[str, str],
        output_paths: Dict[str, str],
        configuration: Dict[str, Any],
        global_stop_event: Any,
        notification_queue: "queue.Queue[GeneratedSeries]",
        message_queue: Any,
    ) -> None:
        super().__init__(name=f"producer-{plugin.name}", daemon=True)
        self.plugin = plugin
        self.parameters = parameters
        self.dataset_paths = dataset_paths
        self.output_paths = output_paths
        self.configuration = configuration
        self.global_stop_event = global_stop_event
        self.notification_queue = notification_queue
        self.message_queue = message_queue
        self.local_stop_event = threading.Event()
        self.cycle_lock = threading.Lock()
        self.cycle = 0

    def request_stop(self) -> None:
        """Request an orderly stop after the current safe generator point."""
        self.local_stop_event.set()

    def set_cycle(self, cycle: int) -> None:
        """Update the cycle metadata used by newly generated data."""
        with self.cycle_lock:
            self.cycle = int(cycle)

    def is_set(self) -> bool:
        """Expose an Event-compatible stop interface to plugins."""
        return bool(
            self.local_stop_event.is_set()
            or self.global_stop_event.is_set()
        )

    def _log(self, message: str) -> None:
        safe_queue_put(self.message_queue, ("log", str(message)))

    def _put_notification(self, notification: GeneratedSeries) -> None:
        wait_seconds = max(
            0.05,
            float(self.configuration["generator"]["wait_seconds"]),
        )
        while not self.is_set():
            try:
                self.notification_queue.put(
                    notification,
                    timeout=wait_seconds,
                )
                return
            except queue.Full:
                continue

    def run(self) -> None:
        """Import the selected generator in this thread and produce data."""
        try:
            module = import_plugin_module(
                self.plugin.path,
                "generator_runtime",
            )
            generator_class = getattr(module, "Generator")
            backend = generator_class(self.parameters)
        except Exception:
            error = traceback.format_exc()
            self._put_notification(GeneratedSeries(0, 0, 0, error))
            self._log(f"Generator could not be initialized:\n{error}")
            return
        sample_index = next_sample_index(self.dataset_paths["images"])
        policy_path = os.path.join(
            self.output_paths["logs"],
            "generation_policy.json",
        )
        self._log(
            f"Generator thread active: {self.plugin.display_name} "
            f"({os.path.basename(self.plugin.path)})."
        )
        while not self.is_set():
            while self.notification_queue.full() and not self.is_set():
                time.sleep(
                    max(
                        0.05,
                        float(
                            self.configuration["generator"]["wait_seconds"]
                        ),
                    )
                )
            if self.is_set():
                break
            with self.cycle_lock:
                cycle = self.cycle + 1
            policy = load_policy(policy_path)
            try:
                saved = backend.generate_series(
                    self.dataset_paths,
                    sample_index,
                    cycle,
                    policy,
                    self,
                    self._log,
                )
            except Exception:
                error = traceback.format_exc()
                self._put_notification(
                    GeneratedSeries(sample_index, 0, cycle, error)
                )
                self._log(f"Generator error:\n{error}")
                break
            if self.is_set():
                break
            self._put_notification(
                GeneratedSeries(sample_index, int(saved), cycle)
            )
            self._log(
                f"Series {sample_index} completed: {saved} images."
            )
            sample_index += 1
