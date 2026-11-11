"""Closed-loop training strategy for version 06.

The controller owns this module. It never imports PyTorch and therefore never
opens a CUDA context. Decisions are applied only at safe round boundaries.
"""

from __future__ import annotations

import copy
import json
import math
import os
import random
import shutil
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from air_core.training_budget import split_candidate_id
from air_trainer.config.manager import save_json_atomic
from air_trainer.constants import TASK_DENOISING, TASK_RING
from air_trainer.core.dataset_index import sample_group, scan_training_records
from air_trainer.core.system_metrics import gpu_memory_details


def adaptive_state_path(output_paths: Dict[str, str]) -> str:
    """Return the persistent controller strategy-state path."""
    return os.path.join(output_paths["logs"], "adaptive_state.json")


def difficulty_manifest_path(output_paths: Dict[str, str]) -> str:
    """Return the hard-sample replay manifest path."""
    return os.path.join(output_paths["logs"], "difficulty_manifest.json")


def generation_policy_path(output_paths: Dict[str, str]) -> str:
    """Return the feedback policy consumed by generator plugins."""
    return os.path.join(output_paths["logs"], "generation_policy.json")


def _load_json(path: str) -> Dict[str, Any]:
    if not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except Exception:
        return {}


def default_hyperparameters(
    task: str,
    configuration: Dict[str, Any],
) -> Dict[str, float]:
    """Return task-independent adaptive hyperparameter controls."""
    training = configuration["training"]
    return {
        "learning_rate": float(training["learning_rate"]),
        "weight_decay": float(training["weight_decay"]),
        "mask_loss_scale": 1.0,
        "image_loss_scale": 1.0,
        "detail_loss_scale": 1.0,
        "augmentation_strength": 1.0,
    }


def _initial_state(task: str, configuration: Dict[str, Any]) -> Dict[str, Any]:
    difficulty = configuration["adaptive"]["difficulty"]
    return {
        "schema_version": 1,
        "task": task,
        "round": 0,
        "base_channels": None,
        "patch_stage": 0,
        "difficulty": float(difficulty.get("initial", 0.35)),
        "last_validation": None,
        "best_validation": None,
        "relative_improvement": None,
        "stagnation_rounds": 0,
        "network_states": {},
        "history": [],
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }


def load_adaptive_state(
    output_paths: Dict[str, str],
    task: str,
    configuration: Dict[str, Any],
) -> Dict[str, Any]:
    """Load and normalize the persistent adaptive state."""
    state = _load_json(adaptive_state_path(output_paths))
    if not state or state.get("task") != task:
        return _initial_state(task, configuration)
    defaults = _initial_state(task, configuration)
    for key, value in defaults.items():
        state.setdefault(key, copy.deepcopy(value))
    if not isinstance(state.get("network_states"), dict):
        state["network_states"] = {}
    if not isinstance(state.get("history"), list):
        state["history"] = []
    return state


def save_adaptive_state(
    output_paths: Dict[str, str],
    state: Dict[str, Any],
) -> None:
    """Persist the complete closed-loop strategy state."""
    state["updated_at"] = datetime.now().isoformat(timespec="seconds")
    save_json_atomic(adaptive_state_path(output_paths), state)


def select_base_channels(
    configuration: Dict[str, Any],
    gpu_ids: Sequence[int],
    state: Dict[str, Any],
) -> int:
    """Select a stable model width from the smallest selected GPU."""
    scaling = configuration["adaptive"]["network_scaling"]
    fixed = max(4, int(configuration["training"]["base_channels"]))
<<<<<<< HEAD
    if str(scaling.get("mode", "fixed")) != "auto_vram":
=======
    if (not bool(configuration["adaptive"].get("enabled", True))
            or str(scaling.get("mode", "fixed")) != "auto_vram"):
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        state["base_channels"] = fixed
        return fixed
    locked = bool(scaling.get("lock_after_first_selection", True))
    stored = state.get("base_channels")
    if locked and isinstance(stored, (int, float)) and int(stored) >= 4:
        return int(stored)
    details = gpu_memory_details(gpu_ids)
    if not details:
        selected = fixed
    else:
        minimum_vram = min(
            float(item["memory_gb"]) for item in details.values()
        )
        selected = fixed
        profiles = scaling.get("profiles", [])
        valid_profiles = [
            item for item in profiles if isinstance(item, dict)
        ]
        valid_profiles.sort(
            key=lambda item: float(item.get("minimum_vram_gb", 0.0))
        )
        for profile in valid_profiles:
            threshold = float(profile.get("minimum_vram_gb", 0.0))
            if minimum_vram >= threshold:
                selected = max(4, int(profile.get("base_channels", fixed)))
    state["base_channels"] = selected
    return selected


def select_networks_for_round(
    networks: Sequence[Any],
    state: Dict[str, Any],
    configuration: Dict[str, Any],
    training_round: int,
) -> List[Any]:
    """Select CNN architectures while retaining scheduled exploration."""
    candidates = list(networks)
    if len(candidates) <= 1:
        return candidates
    settings = configuration["adaptive"].get("network_tournament", {})
    mode = str(settings.get("mode", "all")).strip().lower()
    if mode == "all":
        return candidates
    warmup = max(0, int(settings.get("warmup_rounds", 2)))
    exploration_interval = max(
        0,
        int(settings.get("exploration_interval", 5)),
    )
    if training_round <= warmup:
        return candidates
    if exploration_interval > 0 and training_round % exploration_interval == 0:
        return candidates
    network_states = state.get("network_states", {})
    ranked: List[Tuple[float, str, Any]] = []
    unranked: List[Any] = []
    for network in candidates:
        network_name = str(getattr(network, "name", ""))
        validations = []
        for state_name, record in network_states.items():
            state_network, _loss_name = split_candidate_id(state_name)
            if state_network != network_name or not isinstance(record, dict):
                continue
            try:
                validation = float(record.get("last_validation", np.nan))
            except (TypeError, ValueError):
                continue
            if np.isfinite(validation):
                validations.append(validation)
        if validations:
            ranked.append((float(np.median(validations)), network_name, network))
        else:
            unranked.append(network)
    if unranked:
        return candidates
    ranked.sort(key=lambda item: (item[0], item[1]))
    minimum = max(1, int(settings.get("minimum_networks", 1)))
    if mode == "winner_focus":
        count = minimum
    else:
        count = max(minimum, int(settings.get("top_k", 3)))
    count = min(len(ranked), count)
    return [item[2] for item in ranked[:count]]


def _dataset_band(
    configuration: Dict[str, Any],
    dataset_images: int,
) -> Tuple[int, int]:
    schedule = configuration["adaptive"]["dynamic_schedule"]
    for entry in schedule.get("dataset_bands", []):
        if not isinstance(entry, dict):
            continue
        maximum = entry.get("maximum_images")
        if maximum is None or dataset_images <= int(maximum):
            return (
                max(1, int(entry.get("epochs", 1))),
                max(1, int(entry.get("new_series", 1))),
            )
    training = configuration["training"]
    return (
        max(1, int(training["epochs_per_round"])),
        max(1, int(training["new_series_per_round"])),
    )


def _patch_stage_for_dataset(
    configuration: Dict[str, Any],
    dataset_images: int,
) -> int:
    curriculum = configuration["adaptive"]["patch_curriculum"]
    sizes = [int(value) for value in curriculum.get("sizes", [])]
    thresholds = [
        int(value) for value in curriculum.get("minimum_images_per_stage", [])
    ]
    if not sizes:
        return 0
    stage = 0
    for index in range(min(len(sizes), len(thresholds))):
        if dataset_images >= thresholds[index]:
            stage = index
    return min(stage, len(sizes) - 1)


def plan_training_round(
    configuration: Dict[str, Any],
    state: Dict[str, Any],
    dataset_images: int,
    data_generation_enabled: bool,
) -> Dict[str, Any]:
    """Create the next safe-boundary training plan."""
    training = configuration["training"]
    adaptive = configuration["adaptive"]
    if not bool(adaptive.get("enabled", True)):
        return {
            "epochs": max(1, int(training["epochs_per_round"])),
            "new_series": (
                max(1, int(training["new_series_per_round"]))
                if data_generation_enabled
                else 0
            ),
            "patch_size": max(32, int(training["patch_size"])),
            "base_channels": max(4, int(training["base_channels"])),
            "difficulty": float(state.get("difficulty", 0.35)),
        }
    schedule = adaptive["dynamic_schedule"]
    if bool(schedule.get("enabled", True)):
        epochs, new_series = _dataset_band(configuration, dataset_images)
    else:
        epochs = max(1, int(training["epochs_per_round"]))
        new_series = max(1, int(training["new_series_per_round"]))
    stagnation = int(state.get("stagnation_rounds", 0))
    relative = state.get("relative_improvement")
    plateau_rounds = max(1, int(schedule.get("plateau_rounds", 2)))
    strong_threshold = float(schedule.get("strong_relative_improvement", 0.02))
    if stagnation >= plateau_rounds:
        new_series = int(
            math.ceil(
                new_series
                * float(schedule.get("plateau_series_multiplier", 1.5))
            )
        )
        epochs += 1
    elif isinstance(relative, (int, float)) and relative >= strong_threshold:
        new_series = int(
            math.ceil(
                new_series
                * float(schedule.get("strong_series_multiplier", 0.75))
            )
        )
        epochs = max(1, epochs - 1)
    epochs = int(
        np.clip(
            epochs,
            int(schedule.get("minimum_epochs", 1)),
            int(schedule.get("maximum_epochs", 6)),
        )
    )
    new_series = int(
        np.clip(
            new_series,
            int(schedule.get("minimum_new_series", 1)),
            int(schedule.get("maximum_new_series", 100)),
        )
    )
    if not data_generation_enabled:
        new_series = 0
    curriculum = adaptive["patch_curriculum"]
    patch_size = max(32, int(training["patch_size"]))
    if bool(curriculum.get("enabled", True)):
        sizes = [max(32, int(value)) for value in curriculum.get("sizes", [])]
        if sizes:
            target_stage = _patch_stage_for_dataset(
                configuration,
                dataset_images,
            )
            current_stage = int(state.get("patch_stage", 0))
            if bool(curriculum.get("regress_on_validation_drop", True)):
                regression = float(
                    schedule.get("regression_relative_threshold", 0.02)
                )
                if isinstance(relative, (int, float)) and relative < -regression:
                    target_stage = max(0, current_stage - 1)
            state["patch_stage"] = min(target_stage, len(sizes) - 1)
            patch_size = sizes[state["patch_stage"]]
    return {
        "epochs": epochs,
        "new_series": new_series,
        "patch_size": patch_size,
        "base_channels": max(
            4,
            int(state.get("base_channels") or training["base_channels"]),
        ),
        "difficulty": float(state.get("difficulty", 0.35)),
    }


def _clamp_hyperparameter(
    name: str,
    value: float,
    configuration: Dict[str, Any],
) -> float:
    ranges = configuration["adaptive"]["hyperparameters"].get("ranges", {})
    limits = ranges.get(name)
    if not isinstance(limits, list) or len(limits) != 2:
        return float(value)
    return float(np.clip(value, float(limits[0]), float(limits[1])))


def mutate_hyperparameters(
    values: Dict[str, float],
    configuration: Dict[str, Any],
) -> Dict[str, float]:
    """Return one bounded multiplicative mutation."""
    result = copy.deepcopy(values)
    settings = configuration["adaptive"]["hyperparameters"]
    scale = max(0.0, float(settings.get("mutation_scale", 0.18)))
    for name in result:
        current = max(1e-12, float(result[name]))
        if name == "augmentation_strength":
            proposal = current + random.gauss(0.0, scale * 0.35)
        else:
            proposal = current * math.exp(random.gauss(0.0, scale))
        result[name] = _clamp_hyperparameter(
            name,
            proposal,
            configuration,
        )
    return result


def apply_hyperparameters_to_configuration(
    configuration: Dict[str, Any],
    task: str,
    hyperparameters: Dict[str, float],
) -> Dict[str, Any]:
    """Create a worker configuration with adaptive controls applied."""
    del task
    result = copy.deepcopy(configuration)
    result["training"]["learning_rate"] = float(
        hyperparameters["learning_rate"]
    )
    result["training"]["weight_decay"] = float(
        hyperparameters["weight_decay"]
    )
    result["training"]["augmentation_strength"] = float(
        hyperparameters["augmentation_strength"]
    )
    result.setdefault("loss", {})["runtime_scales"] = {
        "mask": float(hyperparameters["mask_loss_scale"]),
        "image": float(hyperparameters["image_loss_scale"]),
        "detail": float(hyperparameters["detail_loss_scale"]),
    }
    return result


def network_hyperparameters(
    state: Dict[str, Any],
    network_name: str,
    task: str,
    configuration: Dict[str, Any],
) -> Dict[str, float]:
    """Return or initialize one network's current hyperparameters."""
    network_states = state.setdefault("network_states", {})
    network_state = network_states.setdefault(network_name, {})
    values = network_state.get("hyperparameters")
    if not isinstance(values, dict):
        values = default_hyperparameters(task, configuration)
        network_state["hyperparameters"] = values
        network_state["stable_hyperparameters"] = copy.deepcopy(values)
    defaults = default_hyperparameters(task, configuration)
    for key, value in defaults.items():
        values.setdefault(key, value)
    return {key: float(value) for key, value in values.items()}


def select_batch_per_gpu(
    state: Dict[str, Any],
    network_name: str,
    probed_batch: int,
    configuration: Dict[str, Any],
) -> int:
    """Compatibility wrapper; batch control now lives in ``air_core``."""
    del state, network_name, configuration
    return max(1, int(probed_batch))


def _aggregate_validation(
    model_state: Dict[str, Dict[str, Any]],
) -> Optional[float]:
    values = []
    for result in model_state.values():
        try:
            value = float(result.get("validation_loss", np.nan))
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            values.append(value)
    return float(np.median(values)) if values else None


def _relative_improvement(
    previous: Optional[float],
    current: Optional[float],
) -> Optional[float]:
    if previous is None or current is None:
        return None
    denominator = max(abs(previous), 1e-12)
    return float((previous - current) / denominator)


def _adaptive_rule_update(
    values: Dict[str, float],
    relative: Optional[float],
    stagnation: int,
    configuration: Dict[str, Any],
) -> Dict[str, float]:
    updated = copy.deepcopy(values)
    schedule = configuration["adaptive"]["dynamic_schedule"]
    plateau = max(1, int(schedule.get("plateau_rounds", 2)))
    regression = float(schedule.get("regression_relative_threshold", 0.02))
    strong = float(schedule.get("strong_relative_improvement", 0.02))
    if relative is not None and relative < -regression:
        updated["learning_rate"] *= 0.55
        updated["augmentation_strength"] *= 0.90
        updated["detail_loss_scale"] *= 0.95
    elif stagnation >= plateau:
        updated["learning_rate"] *= 0.75
        updated["detail_loss_scale"] *= 1.08
        updated["image_loss_scale"] *= 1.03
    elif relative is not None and relative >= strong:
        updated["learning_rate"] *= 1.03
        updated["augmentation_strength"] *= 1.03
    return {
        name: _clamp_hyperparameter(name, value, configuration)
        for name, value in updated.items()
    }


def _evaluate_existing_trial(
    network_state: Dict[str, Any],
    validation: float,
    configuration: Dict[str, Any],
) -> bool:
    """Return True when the latest trial must roll back."""
    if not bool(network_state.get("trial_active", False)):
        network_state["stable_hyperparameters"] = copy.deepcopy(
            network_state.get("hyperparameters", {})
        )
        return False
    reference = network_state.get("trial_reference")
    margin = float(
        configuration["adaptive"]["hyperparameters"].get(
            "acceptance_margin",
            0.0005,
        )
    )
    accepted = reference is None or validation < float(reference) - margin
    if accepted:
        network_state["stable_hyperparameters"] = copy.deepcopy(
            network_state.get("hyperparameters", {})
        )
    else:
        previous = network_state.get("trial_previous_hyperparameters", {})
        if isinstance(previous, dict) and previous:
            network_state["hyperparameters"] = copy.deepcopy(previous)
    network_state["trial_active"] = False
    network_state["trial_reference"] = None
    network_state["trial_previous_hyperparameters"] = {}
    return not accepted


def _start_trial(
    network_state: Dict[str, Any],
    candidate: Dict[str, float],
    validation: Optional[float],
) -> None:
    current = copy.deepcopy(network_state.get("hyperparameters", {}))
    network_state["trial_previous_hyperparameters"] = current
    network_state["hyperparameters"] = copy.deepcopy(candidate)
    network_state["trial_reference"] = validation
    network_state["trial_active"] = True


def update_after_round(
    state: Dict[str, Any],
    configuration: Dict[str, Any],
    task: str,
    training_round: int,
    plan: Dict[str, Any],
    dataset_images: int,
    model_state: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """Update all closed-loop controls and return rollback actions."""
    adaptive = configuration["adaptive"]
    current_validation = _aggregate_validation(model_state)
    previous_validation = state.get("last_validation")
    relative = _relative_improvement(previous_validation, current_validation)
    schedule = adaptive["dynamic_schedule"]
    plateau_threshold = float(
        schedule.get("plateau_relative_improvement", 0.002)
    )
    if relative is None or relative >= plateau_threshold:
        stagnation = 0
    else:
        stagnation = int(state.get("stagnation_rounds", 0)) + 1
    state["relative_improvement"] = relative
    state["stagnation_rounds"] = stagnation
    state["last_validation"] = current_validation
    best = state.get("best_validation")
    if current_validation is not None:
        if best is None or current_validation < float(best):
            state["best_validation"] = current_validation

    difficulty_settings = adaptive["difficulty"]
    difficulty = float(state.get("difficulty", difficulty_settings["initial"]))
<<<<<<< HEAD
    if bool(difficulty_settings.get("enabled", True)):
=======
    if bool(adaptive.get("enabled", True)) and bool(
        difficulty_settings.get("enabled", True)
    ):
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
        regression = float(schedule.get("regression_relative_threshold", 0.02))
        strong = float(schedule.get("strong_relative_improvement", 0.02))
        plateau_rounds = max(1, int(schedule.get("plateau_rounds", 2)))
        if relative is not None and relative < -regression:
            difficulty -= float(
                difficulty_settings.get("decrease_on_regression", 0.10)
            )
        elif stagnation >= plateau_rounds:
            difficulty += float(
                difficulty_settings.get("increase_on_plateau", 0.08)
            )
        elif relative is not None and relative >= strong:
            difficulty += float(
                difficulty_settings.get("increase_on_success", 0.02)
            )
        difficulty = float(
            np.clip(
                difficulty,
                float(difficulty_settings.get("minimum", 0.05)),
                float(difficulty_settings.get("maximum", 1.0)),
            )
        )
        state["difficulty"] = difficulty

    rollback_networks: List[str] = []
    network_states = state.setdefault("network_states", {})
<<<<<<< HEAD
    mode = str(adaptive["hyperparameters"].get("mode", "off"))
=======
    mode = (
        str(adaptive["hyperparameters"].get("mode", "off"))
        if bool(adaptive.get("enabled", True)) else "off"
    )
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    interval = max(
        1,
        int(adaptive["hyperparameters"].get("interval_rounds", 1)),
    )
    for name, result in model_state.items():
        network_state = network_states.setdefault(name, {})
        current_hparams = network_hyperparameters(
            state,
            name,
            task,
            configuration,
        )
        worker_hparams = result.get("hyperparameters", {})
        if isinstance(worker_hparams, dict):
            for key in current_hparams:
                try:
                    candidate_value = float(worker_hparams[key])
                except (KeyError, TypeError, ValueError):
                    continue
                if np.isfinite(candidate_value):
                    current_hparams[key] = _clamp_hyperparameter(
                        key,
                        candidate_value,
                        configuration,
                    )
        network_state["hyperparameters"] = current_hparams
        try:
            validation = float(result.get("validation_loss", np.nan))
        except (TypeError, ValueError):
            validation = float("nan")
        if np.isfinite(validation):
            if _evaluate_existing_trial(
                network_state,
                validation,
                configuration,
            ):
                rollback_networks.append(name)
            network_state["last_validation"] = validation
            previous_best = network_state.get("best_validation")
            if previous_best is None or validation < float(previous_best):
                network_state["best_validation"] = validation
        batch_control_state = result.get("batch_control_state")
        if isinstance(batch_control_state, dict):
            network_state["batch_control_state"] = copy.deepcopy(
                batch_control_state
            )
        network_state["samples_seen_total"] = int(
            result.get("samples_seen_total", 0) or 0
        )
        network_state["optimizer_steps_total"] = int(
            result.get("optimizer_steps_total", 0) or 0
        )
        performance = result.get("performance")
        if isinstance(performance, dict):
            network_state["last_performance"] = copy.deepcopy(performance)
        if mode == "adaptive":
            network_state["hyperparameters"] = _adaptive_rule_update(
                network_state["hyperparameters"],
                relative,
                stagnation,
                configuration,
            )
        elif mode == "evolutionary" and training_round % interval == 0:
            candidate = mutate_hyperparameters(
                network_state["hyperparameters"],
                configuration,
            )
            _start_trial(
                network_state,
                candidate,
                validation if np.isfinite(validation) else None,
            )

    if mode == "population" and training_round % interval == 0:
        ranked = []
        for name, result in model_state.items():
            try:
                validation = float(
                    result.get("validation_loss", np.inf)
                )
            except (TypeError, ValueError):
                continue
            if np.isfinite(validation):
                ranked.append((name, validation))
        ranked.sort(key=lambda item: item[1])
        if len(ranked) >= 2:
            fraction = float(
                adaptive["hyperparameters"].get(
                    "population_exploit_fraction",
                    0.25,
                )
            )
            count = max(1, int(math.ceil(len(ranked) * fraction)))
            best_names = [name for name, _value in ranked[:count]]
            worst_names = [name for name, _value in ranked[-count:]]
            for index, worst_name in enumerate(worst_names):
                donor_name = best_names[index % len(best_names)]
                donor = network_states[donor_name]["hyperparameters"]
                candidate = mutate_hyperparameters(donor, configuration)
                reference = network_states[worst_name].get("last_validation")
                _start_trial(
                    network_states[worst_name],
                    candidate,
                    reference,
                )
                network_states[worst_name]["population_donor"] = donor_name

    state["round"] = training_round
    completed_epochs = [
        int(result.get("epoch", 0) or 0)
        for result in model_state.values()
        if isinstance(result, dict)
    ]
    history_entry = {
        "time": datetime.now().isoformat(timespec="seconds"),
        "round": training_round,
        "epoch": max(completed_epochs, default=training_round),
        "dataset_images": dataset_images,
        "validation_loss": current_validation,
        "relative_improvement": relative,
        "stagnation_rounds": stagnation,
        "difficulty": difficulty,
        "patch_size": int(plan["patch_size"]),
        "base_channels": int(plan["base_channels"]),
        "epochs": int(plan["epochs"]),
        "new_series": int(plan["new_series"]),
        "samples_per_epoch": int(plan.get("samples_per_epoch", 0)),
        "samples_per_candidate": int(
            plan.get("samples_per_candidate", 0)
        ),
        "networks": {
            name: {
                "validation_loss": result.get("validation_loss"),
                "network": result.get("network"),
                "loss": result.get("loss"),
                "batch_per_gpu": result.get("batch_per_gpu"),
                "peak_vram_percent": result.get("peak_vram_percent"),
                "samples_seen_total": result.get("samples_seen_total"),
                "optimizer_steps_total": result.get(
                    "optimizer_steps_total"
                ),
                "samples_per_candidate_target": result.get(
                    "samples_per_candidate_target"
                ),
                "performance": copy.deepcopy(
                    result.get("performance", {})
                ),
                "hyperparameters": copy.deepcopy(
                    network_states[name].get("hyperparameters", {})
                ),
            }
            for name, result in model_state.items()
        },
    }
    state.setdefault("history", []).append(history_entry)
    state["history"] = state["history"][-500:]
    return {
        "rollback_networks": rollback_networks,
        "history_entry": history_entry,
    }


def update_difficulty_manifest(
    output_paths: Dict[str, str],
    hard_samples: Iterable[Dict[str, Any]],
    configuration: Dict[str, Any],
    training_round: int,
) -> Dict[str, Any]:
    """Update per-sample EMA losses used by replay sampling."""
    path = difficulty_manifest_path(output_paths)
    manifest = _load_json(path)
    alpha = float(configuration["adaptive"]["replay"].get("ema_alpha", 0.35))
    now = datetime.now().isoformat(timespec="seconds")
    for sample in hard_samples:
        identifier = str(sample.get("id", ""))
        if not identifier:
            continue
        try:
            loss = float(sample.get("loss", np.nan))
        except (TypeError, ValueError):
            continue
        if not np.isfinite(loss):
            continue
        previous = manifest.get(identifier, {})
        old_ema = float(previous.get("ema_loss", loss))
        manifest[identifier] = {
            "ema_loss": alpha * loss + (1.0 - alpha) * old_ema,
            "last_loss": loss,
            "observations": int(previous.get("observations", 0)) + 1,
            "last_round": training_round,
            "updated_at": now,
        }
    save_json_atomic(path, manifest)
    return manifest


def build_generation_policy(
    task: str,
    hard_samples: Sequence[Dict[str, Any]],
    difficulty: float,
    training_round: int,
) -> Dict[str, Any]:
    """Build task-specific generator feedback from hard validation samples."""
    metadata = [
        item.get("metadata", {})
        for item in hard_samples
        if isinstance(item.get("metadata"), dict)
    ]
    policy: Dict[str, Any] = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "round": training_round,
        "difficulty": float(np.clip(difficulty, 0.0, 1.0)),
        "hard_sample_count": len(metadata),
    }

    def mean_of(key: str) -> Optional[float]:
        values = []
        for item in metadata:
            try:
                value = float(item.get(key, np.nan))
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                values.append(value)
        return float(np.mean(values)) if values else None

    if task == TASK_DENOISING:
        mapping = {
            "white_std_mean": "white_std",
            "pink_std_mean": "pink_std",
            "hot_density_mean": "hot_density",
            "micro_structure_count_mean": "micro_structure_count",
        }
        for destination, source in mapping.items():
            value = mean_of(source)
            if value is not None:
                policy[destination] = value
    elif task == TASK_RING:
        mapping = {
            "ring_count_mean": "ring_count",
            "ring_intensity_fraction_mean": "ring_intensity_fraction",
            "ring_width_pixels_mean": "ring_width_pixels",
            "ring_center_shift_pixels_mean": (
                "ring_center_shift_pixels"
            ),
            "white_noise_std_mean": "white_noise_std",
        }
        for destination, source in mapping.items():
            value = mean_of(source)
            if value is not None:
                policy[destination] = value
    else:
        for destination, source in (
            ("move_amp_mean", "move_amp"),
            ("scale_amp_mean", "scale_amp"),
        ):
            value = mean_of(source)
            if value is not None:
                policy[destination] = value
        radii = []
        for item in metadata:
            values = item.get("base_radii")
            if isinstance(values, list) and values:
                try:
                    radii.append(float(np.mean(values)))
                except (TypeError, ValueError):
                    continue
        if radii:
            policy["radius_mean"] = float(np.mean(radii))
        vibration_values = []
        for item in metadata:
            values = item.get("vibration_pixels")
            if isinstance(values, list) and values:
                try:
                    vibration_values.append(float(np.mean(values)))
                except (TypeError, ValueError):
                    continue
        if vibration_values:
            policy["vibration_pixels_mean"] = float(
                np.mean(vibration_values)
            )
    return policy



def prune_generated_dataset(
    dataset_paths: Dict[str, str],
    output_paths: Dict[str, str],
    configuration: Dict[str, Any],
    training_round: int,
    log: Any,
) -> int:
    """Limit synthetic data while preserving recent and difficult series."""
    replay = configuration["adaptive"].get("replay", {})
    if not bool(replay.get("prune_generated_dataset", True)):
        return 0
    maximum = max(0, int(replay.get("maximum_generated_images", 0)))
    if maximum <= 0:
        return 0
    records = scan_training_records(dataset_paths)
    if len(records) <= maximum:
        return 0
    manifest = _load_json(difficulty_manifest_path(output_paths))
    grouped: Dict[str, List[Any]] = {}
    for record in records:
        grouped.setdefault(sample_group(record.identifier), []).append(record)
    candidates: List[Tuple[float, float, str, List[Any]]] = []
    recent_rounds = max(0, int(replay.get("recent_rounds", 2)))
    for group_name, members in grouped.items():
        losses = []
        generated_rounds = []
        modified_times = []
        for member in members:
            difficulty = manifest.get(member.identifier, {})
            if not difficulty:
                difficulty = manifest.get(
                    f"generated::{member.identifier}",
                    {},
                )
            try:
                value = float(difficulty.get("ema_loss", np.nan))
            except (TypeError, ValueError):
                value = float("nan")
            if np.isfinite(value):
                losses.append(value)
            if member.json_path:
                metadata = _load_json(member.json_path)
                try:
                    generated_rounds.append(int(metadata.get("cycle", 0)))
                except (TypeError, ValueError):
                    pass
            try:
                modified_times.append(os.path.getmtime(member.image_path))
            except OSError:
                pass
        mean_loss = float(np.mean(losses)) if losses else 0.0
        generated_round = max(generated_rounds) if generated_rounds else 0
        is_recent = generated_round >= training_round - recent_rounds
        protection = mean_loss + (1000.0 if is_recent else 0.0)
        modified = max(modified_times) if modified_times else 0.0
        candidates.append(
            (protection, modified, group_name, members)
        )
    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    removed = 0
    remaining = len(records)
    minimum = max(2, int(configuration["application"][
        "minimum_training_images"
    ]))
    for _protection, _modified, _group, members in candidates:
        if remaining <= maximum or remaining - len(members) < minimum:
            break
        for member in members:
            for file_path in (
                member.image_path,
                member.target_path,
                member.mask_path,
                member.json_path,
            ):
                if file_path and os.path.isfile(file_path):
                    try:
                        os.remove(file_path)
                    except OSError:
                        pass
            manifest.pop(member.identifier, None)
            removed += 1
        remaining -= len(members)
    if removed:
        save_json_atomic(difficulty_manifest_path(output_paths), manifest)
        log(
            f"Dataset pool: removed {removed} easy/old synthetic images; "
            f"{remaining} remain."
        )
    return removed

def rollback_to_best_checkpoint(
    output_paths: Dict[str, str],
    network_name: str,
) -> bool:
    """Replace a failed trial's latest checkpoint with its best checkpoint."""
    checkpoint_root = os.path.join(output_paths["checkpoints"], network_name)
    best = os.path.join(checkpoint_root, "best_model.pt")
    latest = os.path.join(checkpoint_root, "latest_checkpoint.pt")
    if not os.path.isfile(best):
        return False
    temporary = f"{latest}.rollback"
    os.makedirs(checkpoint_root, exist_ok=True)
    shutil.copy2(best, temporary)
    os.replace(temporary, latest)
    best_manifest = f"{best}.manifest.json"
    latest_manifest = f"{latest}.manifest.json"
    if os.path.isfile(best_manifest):
        manifest_temporary = f"{latest_manifest}.rollback"
        shutil.copy2(best_manifest, manifest_temporary)
        os.replace(manifest_temporary, latest_manifest)
    return True
