"""Exercise the v2.0.1 main GUI switches and appearance changes."""

from __future__ import annotations

import copy
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    if os.name != "nt" and not os.environ.get("DISPLAY"):
        print("GUI v2.0.1 test skipped (no display).")
        return
    import tkinter as tk
    from air_core.gui.appearance import select_appearance
    from air_trainer.gui.app import TrainingApp
    from air_inference.gui.app import InferenceApp
    from air_suite.launcher import SuiteLauncher

    with tempfile.TemporaryDirectory() as tmp:
        os.environ["AIR_SUITE_PREFERENCES"] = str(
            Path(tmp) / "launcher_prefs.json")
        trainer_root = tk.Tk()
        trainer_root.withdraw()
        trainer = TrainingApp(trainer_root)
        trainer.parameter_path = str(Path(tmp) / "trainer.json")
        trainer.auto_batch_var.set(False)
        trainer._auto_batch_changed()
        assert trainer.configuration["hardware"]["auto_batch"]["enabled"] is False
        assert Path(trainer.parameter_path).is_file()
        trainer.autonomous_var.set(False)
        trainer._training_mode_changed()
        assert trainer.manual_controls.winfo_manager() == "pack"
        bright = copy.deepcopy(trainer.configuration)
        select_appearance(bright, "bright")
        trainer._apply_configuration(bright)
        assert trainer.root.cget("background") == "#f1f5fa"
        trainer.close()

        infer_root = tk.Tk()
        infer_root.withdraw()
        inference = InferenceApp(infer_root, str(Path(tmp) / "inference.json"))
        inference.parameter_file = str(Path(tmp) / "inference.json")
        inference.auto_batch_var.set(False)
        inference._auto_batch_changed()
        assert not inference.configuration["hardware"]["auto_batch"]["enabled"]
        assert Path(inference.parameter_file).is_file()
        bright = copy.deepcopy(inference.configuration)
        select_appearance(bright, "bright")
        inference._settings_saved(bright)
        assert inference.root.cget("background") == "#f1f5fa"
        inference.close()

        suite_root = tk.Tk()
        suite_root.withdraw()
        launcher = SuiteLauncher(suite_root)
        dialog = tk.Toplevel(suite_root)
        launcher._save_preferences_dialog(
            dialog,
            tk.BooleanVar(value=False),
            tk.BooleanVar(value=False),
            tk.StringVar(value="5"),
            tk.BooleanVar(value=True),
            tk.StringVar(value="bright"),
        )
        assert launcher.preferences["appearance_mode"] == "bright"
        assert suite_root.cget("background") == "#f1f5fa"
        launcher.close()
    print("AIR Suite 2.0.1 GUI controls and themes passed.")


if __name__ == "__main__":
    main()
