"""Shared training-budget helpers for fair cross-model comparisons."""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Tuple


def candidate_id(network_name: str, loss_name: str) -> str:
    """Return a filesystem-safe identity for one CNN/loss candidate."""
    raw = f"{network_name}__{loss_name}"
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("_")


def candidate_label(network_label: str, loss_label: str) -> str:
    """Return a compact display label for one benchmark candidate."""
    return f"{network_label} · {loss_label}"


def split_candidate_id(value: str) -> Tuple[str, str]:
    """Split a candidate identity into network and loss components."""
    network_name, separator, loss_name = str(value).partition("__")
    if not separator:
        return str(value), ""
    return network_name, loss_name


def estimated_training_images(
    dataset_images: int,
    validation_fraction: float,
) -> int:
    """Estimate the deterministic training split used by the Trainer."""
    total = max(2, int(dataset_images))
    validation = max(1, int(round(total * float(validation_fraction))))
    validation = min(validation, total - 1)
    return max(1, total - validation)


def equal_sample_budget(
    dataset_images: int,
    validation_fraction: float,
    epochs: int,
    settings: Dict[str, Any],
) -> Dict[str, int]:
    """Create one equal-sample budget shared by every benchmark candidate.

    ``samples_per_candidate`` is the total target for one CNN/loss pair in the
    current round. A value of zero derives the target from the current training
    split and the planned number of epochs.
    """
    epoch_count = max(1, int(epochs))
    training_images = estimated_training_images(
        dataset_images,
        validation_fraction,
    )
    configured = max(0, int(settings.get("samples_per_candidate", 0)))
    if configured > 0:
        target = configured
    else:
        multiplier = max(0.01, float(settings.get("dataset_multiplier", 1.0)))
        target = int(math.ceil(training_images * epoch_count * multiplier))
    minimum = max(0, int(settings.get("minimum_samples_per_candidate", 0)))
    maximum = max(0, int(settings.get("maximum_samples_per_candidate", 0)))
    target = max(target, minimum)
    if maximum > 0:
        target = min(target, maximum)
    per_epoch = max(1, int(math.ceil(target / epoch_count)))
    effective_total = per_epoch * epoch_count
    return {
        "training_images": training_images,
        "samples_per_epoch": per_epoch,
        "samples_per_candidate": effective_total,
    }


def equal_cumulative_sample_budgets(
    candidate_names: list[str],
    network_states: Dict[str, Any],
    round_samples: int,
    epochs: int,
) -> Dict[str, Dict[str, int]]:
    """Return candidate budgets that converge on one samples-seen target.

    Candidates that have processed fewer samples receive an additional catch-up
    budget. Candidates that are already ahead still process the regular round
    budget, and the common target is therefore based on the largest existing
    samples-seen counter plus ``round_samples``.
    """
    names = [str(value) for value in candidate_names]
    if not names:
        return {}
    current: Dict[str, int] = {}
    for name in names:
        state = network_states.get(name, {})
        if not isinstance(state, dict):
            state = {}
        current[name] = max(0, int(state.get("samples_seen_total", 0) or 0))
    target_total = max(current.values(), default=0) + max(1, int(round_samples))
    epoch_count = max(1, int(epochs))
    budgets: Dict[str, Dict[str, int]] = {}
    for name in names:
        required = max(epoch_count, target_total - current[name])
        per_epoch = max(1, int(math.ceil(required / epoch_count)))
        effective = per_epoch * epoch_count
        budgets[name] = {
            "samples_seen_before": current[name],
            "target_samples_seen": current[name] + effective,
            "samples_per_epoch": per_epoch,
            "samples_per_candidate": effective,
        }
    return budgets
