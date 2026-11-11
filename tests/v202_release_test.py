"""AIR Suite v2.0.2 regression for metadata, appearance and Settings."""

from __future__ import annotations

import ast
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def test_release_structure() -> None:
    from air_core.version import (
        AUTHOR_NAME,
        INFERENCE_NAME,
        INSTITUTE_NAME,
        SUITE_VERSION,
        TRAINER_NAME,
    )
    from air_trainer import version as trainer_version
    from air_inference import version as inference_version
    from air_core.gui.appearance import BRIGHT_COLORS
    from air_trainer.config.defaults import default_configuration as trainer
    from air_inference.config.defaults import default_configuration as inference

    assert SUITE_VERSION == "2.0.2"
    assert AUTHOR_NAME == "Tobias Arlt"
    assert "Helmholtz-Zentrum Berlin" in INSTITUTE_NAME
    assert trainer_version.APP_NAME == TRAINER_NAME == "AIR Trainer"
    assert inference_version.APP_NAME == INFERENCE_NAME == "AIR Inference"
    assert trainer_version.APP_VERSION == inference_version.APP_VERSION
    assert trainer_version.APP_VERSION == SUITE_VERSION
    assert trainer()["appearance"]["bright_colors"] == BRIGHT_COLORS
    assert inference()["appearance"]["bright_colors"] == BRIGHT_COLORS

    for path in ROOT.rglob("*.py"):
        if path.name == "v202_release_test.py" or any(
            part in {".git", "__pycache__"} for part in path.parts
        ):
            continue
        content = path.read_text(encoding="utf-8")
        assert "<<<<<<< HEAD" not in content, path
        assert ">>>>>>>" not in content, path
        assert "Dr.T & ChatGPT" not in content, path
        ast.parse(content, filename=str(path), feature_version=(3, 9))
    imprint = (ROOT / "docs" / "imprint.html").read_text("utf-8")
    assert "AI-assisted development" in imprint
    assert "Artificial intelligence tools" in imprint
    assert "(Version 2.0.2)" in imprint


def test_shared_mode() -> None:
    from air_core.gui.appearance import (
        apply_launcher_appearance,
        launcher_appearance_mode,
    )
    from air_suite.preferences import save_preferences
    from air_trainer.config.defaults import default_configuration as trainer
    from air_inference.config.defaults import default_configuration as inference

    with tempfile.TemporaryDirectory() as directory:
        old_path = os.environ.get("AIR_SUITE_PREFERENCES")
        old_theme = os.environ.pop("AIR_SUITE_THEME", None)
        os.environ["AIR_SUITE_PREFERENCES"] = str(
            Path(directory) / "preferences.json"
        )
        try:
            for mode in ("bright", "dark", "system"):
                save_preferences({"appearance_mode": mode})
                assert launcher_appearance_mode() == mode
                for factory in (trainer, inference):
                    config = factory()
                    assert apply_launcher_appearance(config)
                    assert config["appearance"]["mode"] == mode
            os.environ["AIR_SUITE_THEME"] = "bright"
            assert launcher_appearance_mode() == "bright"
        finally:
            if old_path is None:
                os.environ.pop("AIR_SUITE_PREFERENCES", None)
            else:
                os.environ["AIR_SUITE_PREFERENCES"] = old_path
            if old_theme is None:
                os.environ.pop("AIR_SUITE_THEME", None)
            else:
                os.environ["AIR_SUITE_THEME"] = old_theme


def test_gui() -> None:
    import tkinter as tk
    from tkinter import ttk

    from air_core.gui.appearance import BRIGHT_COLORS
    from air_suite.preferences import save_preferences
    from air_trainer.gui.app import TrainingApp
    from air_trainer.gui.settings import SettingsDialog
    from air_inference.gui.app import InferenceApp

    with tempfile.TemporaryDirectory() as directory:
        os.environ["AIR_SUITE_PREFERENCES"] = str(
            Path(directory) / "preferences.json"
        )
        save_preferences({"appearance_mode": "bright"})
        trainer_root = tk.Tk()
        trainer = TrainingApp(trainer_root)
        assert trainer_root.title() == "AIR Trainer"
        assert trainer.configuration["colors"] == BRIGHT_COLORS
        titles = [
            widget.cget("text")
            for widget in trainer.header_frame.winfo_children()
            if isinstance(widget, ttk.Label)
            and widget.cget("style") == "CompactTitle.TLabel"
        ]
        assert titles == ["AIR Trainer"], titles
        with tempfile.TemporaryDirectory() as savedir:
            new_file = str(Path(savedir) / "trainer_parameters.json")
            applied = []
            dialog = SettingsDialog(
                trainer_root,
                trainer.configuration,
                new_file,
                trainer.generators,
                trainer.losses,
                applied.append,
                lambda _configuration: None,
            )
            dialog.category_var.set("Training")
            dialog._render_category("Training")
            entry = dialog.bindings[("training", "learning_rate")]
            entry.variable.set("0.0003")
            buttons = [
                str(w.cget("text"))
                for w in dialog.window.winfo_children()
                if isinstance(w, ttk.Button)
            ]
            assert "Apply" not in buttons
            dialog.save()
            assert not dialog.window.winfo_exists()
            assert applied and applied[-1]["training"]["learning_rate"] == 0.0003
            loaded = json.loads(Path(new_file).read_text(encoding="utf-8"))
            assert loaded["training"]["learning_rate"] == 0.0003
        trainer.close()

        inference_root = tk.Tk()
        inference = InferenceApp(
            inference_root, str(Path(directory) / "inference.json")
        )
        assert inference_root.title() == "AIR Inference"
        assert inference.configuration["colors"] == BRIGHT_COLORS
        labels = [
            w.cget("text")
            for w in inference_root.winfo_children()[0].winfo_children()[0].winfo_children()
            if isinstance(w, ttk.Label)
            and w.cget("style") == "CompactTitle.TLabel"
        ]
        assert labels == ["AIR Inference"], labels
        inference.close()


def main() -> None:
    test_release_structure()
    test_shared_mode()
    if os.name == "nt" or os.environ.get("DISPLAY"):
        test_gui()
    print("AIR Suite v2.0.2 shared identity, themes and Settings passed.")


if __name__ == "__main__":
    main()
