"""End-to-end GUI workflow test for automatic model and image preview."""

from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import tempfile
import time
from pathlib import Path

from inference_integration_test import _create_checkpoint, _create_images


def main() -> int:
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        print("AIR Inference GUI workflow test skipped: no display.")
        return 0

    import tkinter as tk

    from air_inference.config.paths import default_parameter_file
    from air_inference.gui.app import InferenceApp

    with tempfile.TemporaryDirectory(prefix="air_gui_workflow_") as temp:
        root_path = Path(temp)
        checkpoint = (
            root_path
            / "models"
            / "denoising"
            / "checkpoints"
            / "unet"
            / "best_model.pt"
        )
        _create_checkpoint(checkpoint)
        input_root = root_path / "input"
        _create_images(input_root)

        try:
            root = tk.Tk()
        except tk.TclError:
            print(
                "AIR Inference GUI workflow test skipped: "
                "display unavailable."
            )
            return 0
        app = InferenceApp(root, default_parameter_file())
        app.input_var.set(str(input_root))
        app.model_root_var.set(str(root_path / "models"))
        app.output_is_automatic = True
        app._scan_images_async()
        app._scan_models_async()

        deadline = time.monotonic() + 90.0
        while time.monotonic() < deadline:
            root.update()
            if (
                app.preview_path
                and os.path.isfile(app.preview_path)
                and app.preview_worker is None
            ):
                break
            time.sleep(0.05)
        assert app.models
        assert len(app.image_files) == 4
        assert app.input_count_var.get() == "4 image(s)"
        assert app.model_count_var.get() == "1 model(s)"
        assert app.selected_model is not None
        assert app.preview_path and os.path.isfile(app.preview_path)
        assert app.preview.original is not None
        app.close()

    print("AIR Inference automatic-preview GUI workflow test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
