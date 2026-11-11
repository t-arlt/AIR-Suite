"""AIR Suite v2 manual/autonomous control contract regression."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import tempfile
from pathlib import Path

from air_core.training_controls import (
    apply_control_configuration,
    control_path,
    read_controls,
    validate_controls,
    write_controls,
)
from air_trainer.config.defaults import default_configuration
from air_trainer.training.adaptive_strategy import plan_training_round


def main() -> None:
    defaults = default_configuration()
    with tempfile.TemporaryDirectory() as temporary:
        paths = {"logs": str(Path(temporary))}
        file_path = control_path(paths)
        controls = {
            "autonomous": False,
            "learning_rate": 0.00014,
            "weight_decay": 0.000001,
            "batch_per_gpu": 3,
        }
        write_controls(file_path, controls)
        assert read_controls(file_path, {}) == controls
        state = {"difficulty": 0.3}
        apply_control_configuration(defaults, controls)
        assert defaults["adaptive"]["enabled"] is False
        assert defaults["hardware"]["auto_batch"]["enabled"] is True
        assert defaults["adaptive"]["dynamic_batch"]["enabled"] is False
        # The runtime batch policy is independent of scientific autonomy.
        apply_control_configuration(defaults, {**controls,
                                              "auto_batch_enabled": False})
        assert defaults["hardware"]["auto_batch"]["enabled"] is False
        apply_control_configuration(defaults, {**controls,
                                              "auto_batch_enabled": True})
        assert defaults["hardware"]["auto_batch"]["enabled"] is True
        assert defaults["hardware"]["batch_per_gpu"] == 3
        assert defaults["training"]["learning_rate"] == 0.00014
        plan = plan_training_round(defaults, state, 10, True)
        assert plan["patch_size"] == defaults["training"]["patch_size"]
        assert plan["epochs"] == defaults["training"]["epochs_per_round"]
        assert plan["new_series"] == defaults["training"]["new_series_per_round"]
        controls["learning_rate"] = 0.00009
        write_controls(file_path, controls)
        assert read_controls(file_path, {})["learning_rate"] == 0.00009
        Path(file_path).write_text("partial file", encoding="utf-8")
        assert read_controls(file_path, controls)["learning_rate"] == 0.00009
        for invalid in (float("nan"), -1.0, 9999.0):
            try:
                validate_controls({"learning_rate": invalid})
            except ValueError:
                pass
            else:
                raise AssertionError(f"Unsafe learning rate accepted: {invalid}")
        controls["autonomous"] = True
        write_controls(file_path, controls)
        apply_control_configuration(defaults, read_controls(file_path, controls))
        assert defaults["adaptive"]["enabled"] is True
    print("AIR Suite v2 training controls test passed.")


if __name__ == "__main__":
    main()
