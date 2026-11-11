"""Regression tests for AIR Suite v1.3.1 training fairness controls."""

from __future__ import annotations

import copy
import os
import sys

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def main() -> None:
    from air_core.batch_control import (
        initialize_batch_state,
        observe_vram_and_adjust,
    )
    from air_core.training_budget import (
        equal_cumulative_sample_budgets,
        equal_sample_budget,
    )
    from air_trainer.config.manager import load_configuration
    from air_trainer.core.paths import default_parameter_file

    configuration = load_configuration(default_parameter_file())
    hardware = configuration["hardware"]
    if int(hardware["num_workers"]) != 8:
        raise RuntimeError("Linux DataLoader default is not 8.")
    if int(hardware["num_workers_windows"]) != 4:
        raise RuntimeError("Windows DataLoader default is not 4.")
    if not bool(hardware.get("persistent_workers", False)):
        raise RuntimeError("Persistent DataLoader workers are not enabled.")
    if int(hardware.get("prefetch_factor", 0)) != 4:
        raise RuntimeError("The DataLoader prefetch default is not 4.")
    if int(configuration["generator"].get("num_workers_gen", 0)) < 1:
        raise RuntimeError("The CPU generator pool is disabled.")

    # The test measures the enabled VRAM policy, regardless of the user's
    # persisted manual/autonomous toggle in config/trainer_parameters.json.
    settings = copy.deepcopy(configuration["adaptive"]["dynamic_batch"])
    settings["enabled"] = True
    batch, state, changed = initialize_batch_state(
        None,
        "signature-a",
        selected_batch=10,
        safe_maximum=64,
        settings=settings,
    )
    if not changed or batch != 10:
        raise RuntimeError("Initial batch calibration failed.")
    for _index in range(2):
        batch, state, reason = observe_vram_and_adjust(
            state,
            batch,
            40.0,
            settings,
        )
        if batch != 10 or reason != "awaiting_confirmed_vram_trend":
            raise RuntimeError("Batch changed before enough measurements.")
    batch, state, reason = observe_vram_and_adjust(
        state,
        batch,
        40.0,
        settings,
    )
    if batch != 11 or reason != "confirmed_low_vram_ramp_up":
        raise RuntimeError("Confirmed low VRAM did not increase batch by 10%.")
    batch, state, reason = observe_vram_and_adjust(
        state,
        batch,
        40.0,
        settings,
    )
    if batch != 12 or reason != "confirmed_low_vram_ramp_up":
        raise RuntimeError("The low-VRAM ramp did not continue per epoch.")
    batch, state, changed = initialize_batch_state(
        state,
        "signature-b",
        selected_batch=20,
        safe_maximum=32,
        settings=settings,
    )
    if not changed or batch != 20 or state.get("measurements"):
        raise RuntimeError("Hardware/architecture recalibration did not reset.")
    for _index in range(2):
        batch, state, reason = observe_vram_and_adjust(
            state,
            batch,
            96.0,
            settings,
        )
        if batch != 20 or reason != "awaiting_confirmed_vram_trend":
            raise RuntimeError("Batch decreased before enough measurements.")
    batch, state, reason = observe_vram_and_adjust(
        state,
        batch,
        96.0,
        settings,
    )
    if batch != 18 or reason != "confirmed_high_vram_ramp_down":
        raise RuntimeError("Confirmed high VRAM did not reduce batch by 10%.")
    batch, state, reason = observe_vram_and_adjust(
        state,
        batch,
        80.0,
        settings,
    )
    if batch != 18 or reason != "vram_within_target_band":
        raise RuntimeError("The batch ramp did not stop in the target band.")

    round_budget = equal_sample_budget(
        dataset_images=100,
        validation_fraction=0.1,
        epochs=2,
        settings={
            "samples_per_candidate": 0,
            "dataset_multiplier": 1.0,
            "minimum_samples_per_candidate": 0,
            "maximum_samples_per_candidate": 0,
        },
    )
    budgets = equal_cumulative_sample_budgets(
        ["a", "b", "c"],
        {
            "a": {"samples_seen_total": 1000},
            "b": {"samples_seen_total": 600},
            "c": {"samples_seen_total": 100},
        },
        round_budget["samples_per_candidate"],
        epochs=2,
    )
    targets = {item["target_samples_seen"] for item in budgets.values()}
    if len(targets) != 1:
        raise RuntimeError("Candidates do not converge on one sample target.")
    if not (budgets["c"]["samples_per_candidate"] > budgets["b"][
        "samples_per_candidate"
    ] > budgets["a"]["samples_per_candidate"]):
        raise RuntimeError("Catch-up sample budgets are not ordered correctly.")

    print("AIR Suite v1.3.1 performance/fairness tests passed.")


if __name__ == "__main__":
    main()
