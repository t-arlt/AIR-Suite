"""Smoke-test the English GUI, settings categories and loss selector."""

from __future__ import annotations

import copy
import os
import sys
import time

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def main() -> None:
    import tkinter as tk

    from air_trainer.constants import DATA_MODE_LABELS
    from air_trainer.gui.app import TrainingApp
    from air_trainer.gui.settings import SettingsDialog

    root = tk.Tk()
    root.withdraw()
    app = TrainingApp(root)
    root.update_idletasks()
    root.update()
    original = copy.deepcopy(app.configuration)
    if app.style.theme_use() != "clam":
        raise RuntimeError("The GUI does not use the clam theme.")
    # Icon assets are optional during development; keep the same path so
    # users can add the provided artwork later.
    if int(app.header_icon.label.cget("highlightthickness")) != 0:
        raise RuntimeError("The header icon has an unwanted outline.")
    placement = app.header_icon.label.grid_info()
    if int(placement.get("column", -1)) != 0:
        raise RuntimeError("The Trainer icon must precede the title.")
    if app.help_button.master is not app.header_frame:
        raise RuntimeError("Help must be in the Trainer header.")
    if app.settings_button.master is not app.header_frame:
        raise RuntimeError("Settings must be in the Trainer header.")
    if set(app.data_mode_combo["values"]) != set(DATA_MODE_LABELS.values()):
        raise RuntimeError("Not all three data modes are listed.")
    if not app.real_entry.winfo_exists():
        raise RuntimeError("The real-data preview input is missing.")
    if not app.loss_checkbuttons or not app._selected_losses():
        raise RuntimeError("The multi-choice loss selector is missing.")
    columns = (
        int(app.network_box.grid_info()["column"]),
        int(app.loss_box.grid_info()["column"]),
        int(app.gpu_box.grid_info()["column"]),
    )
    if len(app.loss_checkbuttons) < 2:
        raise RuntimeError("Too few task-compatible loss choices are shown.")
    for variable in app.loss_vars.values():
        variable.set(True)
    if len(app._selected_losses()) < 2:
        raise RuntimeError("Multiple loss functions cannot be selected.")
    notebook_tabs = [
        app.parameter_notebook.tab(tab_id, "text")
        for tab_id in app.parameter_notebook.tabs()
    ]
    if notebook_tabs != ["Network training", "Hardware", "Autonomous"]:
        raise RuntimeError("The three parameter-history tabs are missing.")
    if columns != (0, 1, 2):
        raise RuntimeError(
            "CNN, loss and GPU selection are not ordered left-to-right."
        )

    dialog = SettingsDialog(
        root,
        app.configuration,
        app.parameter_path,
        app.generators,
        app.losses,
        app._apply_configuration,
        lambda _configuration: None,
    )
    required_categories = {
        "Autonomous strategy · Dynamic schedule",
        "Autonomous strategy · Dynamic batch size",
        "Autonomous strategy · Training budget",
        "Autonomous strategy · Hyperparameter search",
        "Performance profiling",
        "CT motion generator · Image parameters",
        "CT motion generator · Motion parameters",
        "CT motion generator · Phantom parameters",
        "Denoising generator · Noise types · Synthetic Denoising",
        "Denoising generator · Hot pixels · Synthetic Denoising",
        "Denoising generator · Object parameters · Synthetic Denoising",
        "Loss functions · Defaults",
        "Loss function · Denoising · Detail-Preserving Composite",
        "Ring-artifact generator · Ring parameters",
        "Ring-artifact generator · Additional noise",
        "Ring-artifact generator · GT-mask parameters",
        "Loss function · Ring · L1 + SSIM + Radial Gradient",
    }
    missing = required_categories - set(dialog.category_paths)
    if missing:
        raise RuntimeError(f"Missing settings categories: {sorted(missing)}")
    if ("training", "augmentation_strength") not in dialog.category_paths[
        "Training"
    ]:
        raise RuntimeError("Augmentation strength is missing from Settings.")

    color_category = next(
        label for label in dialog.category_paths if label == "Colors"
    )
    dialog.category_var.set(color_category)
    dialog._render_category(color_category)
    root.update_idletasks()
    root.update()
    accent_path = ("colors", "accent")
    binding = dialog.bindings.get(accent_path)
    if binding is None:
        raise RuntimeError("The color selector is missing in settings.")
    default_labels = [
        str(widget.cget("text"))
        for widget in dialog.scroll.content.winfo_children()
        if hasattr(widget, "cget")
        and str(widget.winfo_class()) in {"TLabel", "Label"}
        and str(widget.cget("text")).startswith("Default:")
    ]
    if not default_labels:
        raise RuntimeError("Default values are not shown beside parameters.")
    binding.variable.set("#245b8f")
    root.update_idletasks()
    root.update()
    if app.configuration["colors"]["accent"] != "#245b8f":
        raise RuntimeError("Live color changes were not applied immediately.")
    dialog.cancel()
    root.update_idletasks()
    root.update()
    if app.configuration["colors"]["accent"] != original["colors"]["accent"]:
        raise RuntimeError("Cancel did not restore the previous color theme.")
    app.close()
    for _index in range(5):
        time.sleep(0.02)
    print("GUI and settings smoke test passed.")


if __name__ == "__main__":
    main()
