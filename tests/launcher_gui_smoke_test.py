"""Create and destroy the AIR Suite launcher when a display is available."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    source = (PROJECT_ROOT / "air_suite" / "launcher.py").read_text(
        encoding="utf-8"
    )
    if "import torch" in source:
        raise RuntimeError("AIR Suite launcher must not import PyTorch.")
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        print("AIR Suite launcher GUI smoke test skipped: no display.")
        return 0

    import tkinter as tk

    from air_suite.launcher import SuiteLauncher

    try:
        root = tk.Tk()
    except tk.TclError:
        print("AIR Suite launcher GUI smoke test skipped: display unavailable.")
        return 0
    app = SuiteLauncher(root)
    deadline = time.time() + 1.0
    while time.time() < deadline:
        root.update_idletasks()
        root.update()
        time.sleep(0.03)
    if not root.title().startswith("AIR Suite v"):
        raise RuntimeError("Unexpected launcher title.")
    if not app.environment_tree.winfo_exists():
        raise RuntimeError("Environment status table is missing.")
    if not app.system_text.winfo_exists():
        raise RuntimeError("System information panel is missing.")
    if not callable(app.open_preferences) or not callable(app.open_help):
        raise RuntimeError("Preferences or Help action is missing.")
    if not app.environment_tree.get_children():
        raise RuntimeError("Environment status table did not populate.")
    app.close()
    print("AIR Suite launcher GUI smoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
