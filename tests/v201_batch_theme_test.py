"""AIR Suite 2.0.2: theme migration, batch controls, probe/resume policy."""

from __future__ import annotations

import copy
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from air_core.batch_control import (
    initialize_batch_state,
    observe_vram_and_adjust,
)
from air_core.gui import appearance
from air_core.training_controls import (
    apply_control_configuration,
    read_controls,
    write_controls,
)
from air_trainer.config.defaults import default_configuration
from air_inference.config.defaults import default_configuration as infer_defaults
import air_inference.batch_probe as inference_batch
import air_trainer.training.batch_probe as trainer_batch


def test_colors() -> None:
    a = default_configuration()
    b = infer_defaults()
    for settings in (a, b):
        assert settings["appearance"]["mode"] == "system"
        assert settings["appearance"]["dark_colors"]["background"] == "#0b111a"
        appearance.select_appearance(settings, "bright")
        assert settings["colors"]["background"] == appearance.BRIGHT_COLORS["background"]
        settings["colors"]["accent"] = "#13579b"
        appearance.remember_active_colors(settings)
        appearance.select_appearance(settings, "dark")
        assert settings["colors"]["background"] == "#0b111a"
        appearance.select_appearance(settings, "bright")
        assert settings["colors"]["accent"] == "#13579b"
        settings["appearance"]["mode"] = "system"
        original = appearance.system_color_mode
        try:
            appearance.system_color_mode = lambda: "bright"
            appearance.apply_appearance(settings)
            assert settings["colors"]["background"] == appearance.BRIGHT_COLORS["background"]
            appearance.system_color_mode = lambda: "dark"
            assert appearance.refresh_system_appearance(settings)
            assert settings["colors"]["background"] == "#0b111a"
        finally:
            appearance.system_color_mode = original


def test_independent_manual_batch() -> None:
    config = default_configuration()
    with tempfile.TemporaryDirectory() as directory:
        path = str(Path(directory) / "controls.json")
        controls = {"autonomous": False, "auto_batch_enabled": True,
                    "learning_rate": 0.0002,
                    "weight_decay": 0.00001, "batch_per_gpu": 2}
        write_controls(path, controls)
        assert read_controls(path, controls) == controls
        apply_control_configuration(config, controls)
        assert not config["adaptive"]["enabled"]
        assert config["hardware"]["auto_batch"]["enabled"]
        assert not config["adaptive"]["dynamic_batch"]["enabled"]
        controls["auto_batch_enabled"] = False
        write_controls(path, controls)
        apply_control_configuration(config, read_controls(path, controls))
        assert not config["hardware"]["auto_batch"]["enabled"]
        controls["autonomous"] = True
        controls["auto_batch_enabled"] = True
        apply_control_configuration(config, controls)
        assert config["adaptive"]["enabled"]
        assert config["adaptive"]["dynamic_batch"]["enabled"]
        _, state, _ = initialize_batch_state(
            None, "same", 3, 5, config["adaptive"]["dynamic_batch"]
        )
        next_size, _, reason = observe_vram_and_adjust(
            state, 3, 30.0,
            {**config["adaptive"]["dynamic_batch"], "enabled": False},
        )
        assert next_size == 3 and reason == "dynamic_batch_disabled"


def test_start_probe_independent_of_switch() -> None:
    config = default_configuration()
    config["hardware"]["auto_batch"].update({
        "enabled": False,
        "minimum_per_gpu": 1,
        "maximum_per_gpu": 2,
        "safety_factor": 1.0,
    })
    network = SimpleNamespace(
        name="test_unet", display_name="Test U-Net", file_hash="hash"
    )
    loss = SimpleNamespace(
        name="test_loss", display_name="Test Loss", file_hash="loss_hash"
    )
    called = []
    old_probe = trainer_batch._probe_candidate
    old_key = trainer_batch._cache_key
    try:
        trainer_batch._probe_candidate = (
            lambda *args: (called.append(args[-1]) or True, "")
        )
        trainer_batch._cache_key = lambda *args: "stable_signature"
        with tempfile.TemporaryDirectory() as directory:
            cache = str(Path(directory) / "cache.json")
            Path(cache).write_text(json.dumps({
                "stable_signature": {"batch_per_gpu": 11,
                                     "probed_maximum": 12}
            }), encoding="utf-8")
            logs = []
            plan = trainer_batch.find_safe_batch_plan(
                network, loss, "denoising", config, [0], cache,
                logs.append, force_probe=True,
            )
            assert called == [1, 2], called
            assert not plan["from_cache"]
            assert plan["batch_per_gpu"] == 2
            assert any("isolated auto-batch calibration" in line
                       for line in logs)
            called.clear()
            result = trainer_batch.find_safe_batch_plan(
                network, loss, "denoising", config, [0], cache,
                logs.append,
            )
            assert result["batch_per_gpu"] == config["hardware"]["batch_per_gpu"]
            assert not called
    finally:
        trainer_batch._probe_candidate = old_probe
        trainer_batch._cache_key = old_key


def test_inference_cache_when_off() -> None:
    config = infer_defaults()
    config["hardware"]["auto_batch"]["enabled"] = False
    old_key = inference_batch._cache_key
    old_load = inference_batch._load_cache
    old_probe = inference_batch._run_candidate
    try:
        inference_batch._cache_key = lambda *args: "matching_model"
        inference_batch._load_cache = lambda: {"matching_model": 5}
        inference_batch._run_candidate = lambda *args: (
            (_ for _ in ()).throw(AssertionError("Probe should not run"))
        )
        logs = []
        selected = inference_batch.determine_batch_per_gpu(
            {}, [0], 128, config, logs.append
        )
        assert selected == 5
        assert any("no calibration" in line for line in logs)
        inference_batch._load_cache = lambda: {}
        selected = inference_batch.determine_batch_per_gpu(
            {}, [0], 128, config, logs.append
        )
        assert selected == config["hardware"]["batch_per_gpu"]
    finally:
        inference_batch._cache_key = old_key
        inference_batch._load_cache = old_load
        inference_batch._run_candidate = old_probe


def main() -> None:
    test_colors()
    test_independent_manual_batch()
    test_start_probe_independent_of_switch()
    test_inference_cache_when_off()
    print("AIR Suite 2.0.2 batch and theme regression passed.")


if __name__ == "__main__":
    main()
