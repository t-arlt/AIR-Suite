"""Queue helpers shared by GUI, controller and worker processes."""

from __future__ import annotations

from datetime import datetime
from typing import Any


def safe_queue_put(target_queue: Any, item: Any) -> None:
    """Write to a Queue or one-way multiprocessing Connection safely."""
    try:
        put_method = getattr(target_queue, "put", None)
        if callable(put_method):
            put_method(item)
            return
        send_method = getattr(target_queue, "send", None)
        if callable(send_method):
            send_method(item)
    except Exception:
        pass


def process_log(message_queue: Any, message: str) -> None:
    """Send a timestamp-free log message to the GUI/controller."""
    safe_queue_put(message_queue, ("log", str(message)))


def console_log(message: str) -> None:
    """Write one timestamped line to stdout."""
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] {message}", flush=True)
