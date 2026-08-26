"""DataLoader construction inside model worker processes."""

from __future__ import annotations

import os
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from torch import as_tensor, double
from torch.utils.data import DataLoader, WeightedRandomSampler

from air_trainer.core.dataset_index import SampleRecord, split_records
from air_trainer.training.dataset import (
    RestorationDataset,
    collate_samples,
    load_json_dict,
)


def data_loader_workers(configuration: Dict[str, Any]) -> int:
    """Return the configured platform-specific DataLoader worker count."""
    hardware = configuration["hardware"]
    if os.name == "nt":
        return max(0, int(hardware.get("num_workers_windows", 4)))
    return max(0, int(hardware.get("num_workers", 8)))


def _sample_weights(
    records: Sequence[SampleRecord],
    configuration: Dict[str, Any],
    manifest: Dict[str, Any],
    current_round: int,
) -> Sequence[float]:
    settings = configuration.get("adaptive", {}).get("replay", {})
    if not bool(settings.get("enabled", False)):
        return [1.0 for _record in records]
    scores = []
    for record in records:
        entry = manifest.get(record.identifier, {})
        try:
            value = float(entry.get("ema_loss", np.nan))
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            scores.append(value)
    if scores:
        medium_cut, hard_cut = np.quantile(
            np.asarray(scores, dtype=np.float64),
            (0.55, 0.85),
        )
    else:
        medium_cut = 0.0
        hard_cut = float("inf")
    weights = []
    recent_rounds = max(0, int(settings.get("recent_rounds", 2)))
    for record in records:
        entry = manifest.get(record.identifier, {})
        try:
            score = float(entry.get("ema_loss", np.nan))
        except (TypeError, ValueError):
            score = float("nan")
        if np.isfinite(score) and score >= hard_cut:
            weight = float(settings.get("hard_weight", 3.0))
        elif np.isfinite(score) and score >= medium_cut:
            weight = float(settings.get("medium_weight", 1.6))
        elif np.isfinite(score):
            weight = float(settings.get("easy_weight", 0.8))
        else:
            weight = 1.0
        metadata = load_json_dict(record.json_path)
        try:
            generated_round = int(metadata.get("cycle", -1000000))
        except (TypeError, ValueError):
            generated_round = -1000000
        if recent_rounds > 0 and generated_round >= (
            current_round - recent_rounds + 1
        ):
            weight *= float(settings.get("recent_weight", 2.0))
        weights.append(max(1e-6, weight))
    return weights


def _training_sampler(
    records: Sequence[SampleRecord],
    configuration: Dict[str, Any],
    manifest: Dict[str, Any],
    current_round: int,
    samples_per_epoch: int,
) -> Optional[WeightedRandomSampler]:
    """Return a sampler with an exact, fair sample budget when requested."""
    settings = configuration.get("adaptive", {}).get("replay", {})
    configured = max(0, int(settings.get("samples_per_epoch", 0)))
    sample_count = max(0, int(samples_per_epoch)) or configured
    replay_enabled = bool(settings.get("enabled", False))
    if sample_count <= 0 and not replay_enabled:
        return None
    if sample_count <= 0:
        sample_count = len(records)
    weights = _sample_weights(
        records,
        configuration,
        manifest,
        current_round,
    )
    return WeightedRandomSampler(
        as_tensor(weights, dtype=double),
        num_samples=max(1, sample_count),
        replacement=True,
    )


def build_data_loaders(
    records: Sequence[SampleRecord],
    configuration: Dict[str, Any],
    batch_size: int,
    use_cuda: bool,
    required_multiple: int,
    difficulty_manifest: Optional[Dict[str, Any]] = None,
    current_round: int = 0,
    samples_per_epoch: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """Build loaders with deterministic validation and equal sample budgets."""
    training_records, validation_records = split_records(
        records,
        float(configuration["training"]["validation_fraction"]),
    )
    if not training_records or not validation_records:
        raise RuntimeError("The training or validation split is empty.")
    training_dataset = RestorationDataset(
        training_records,
        configuration,
        augment=bool(configuration["training"]["augmentation"]),
        random_crop=True,
        required_multiple=required_multiple,
    )
    validation_dataset = RestorationDataset(
        validation_records,
        configuration,
        augment=False,
        random_crop=False,
        required_multiple=required_multiple,
    )
    workers = data_loader_workers(configuration)
    hardware = configuration["hardware"]
    common: Dict[str, Any] = {
        "num_workers": workers,
        "pin_memory": bool(use_cuda and hardware["pin_memory"]),
        "collate_fn": collate_samples,
    }
    if workers > 0:
        common["persistent_workers"] = bool(
            hardware.get("persistent_workers", True)
        )
        common["prefetch_factor"] = max(
            1,
            int(hardware.get("prefetch_factor", 4)),
        )
    sampler = _training_sampler(
        training_records,
        configuration,
        difficulty_manifest or {},
        current_round,
        samples_per_epoch,
    )
    training_loader = DataLoader(
        training_dataset,
        batch_size=batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        drop_last=False,
        **common,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        **common,
    )
    return training_loader, validation_loader
