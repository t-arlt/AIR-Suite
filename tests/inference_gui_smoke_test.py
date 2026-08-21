"""Create and destroy the AIR Inference GUI when a display is available."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def main() -> int:
    source = (PROJECT_ROOT / "air_inference" / "gui" / "app.py").read_text(
        encoding="utf-8"
    )
    assert "import torch" not in source
    assert (PROJECT_ROOT / "air_inference" / "assets" / "icon.png").is_file()
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        print("AIR Inference GUI smoke test skipped: no display.")
        return 0
    import tkinter as tk

    from air_inference.config.paths import default_parameter_file
    import air_inference.gui.app as app_module

    app_module.available_gpu_descriptions = lambda: [
        (0, "Test GPU 0"),
        (1, "Test GPU 1"),
    ]
    InferenceApp = app_module.InferenceApp

    try:
        root = tk.Tk()
    except tk.TclError:
        print("AIR Inference GUI smoke test skipped: display unavailable.")
        return 0
    app = InferenceApp(root, default_parameter_file())
    root.update_idletasks()
    assert app.root.title().startswith("AIR Inference Studio")
    assert app.preview.canvas.winfo_exists()
    assert app.device_var.get() == "CUDA: 0,1"
    assert app._selected_gpu_ids() == [0, 1]
    app.closing = True
    app.monitor_stop.set()
    root.destroy()
    print("AIR Inference GUI smoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
