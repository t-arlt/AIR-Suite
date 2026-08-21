"""DataLoader construction inside model worker processes."""

from __future__ import annotations

import os
from typing import Any, Dict, Sequence, Tuple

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
    """Use conservative Windows defaults for spawned worker processes."""
    hardware = configuration["hardware"]
    if os.name == "nt":
        return max(0, int(hardware.get("num_workers_windows", 0)))
    return max(0, int(hardware.get("num_workers", 0)))


def _replay_sampler(
    records: Sequence[SampleRecord],
    configuration: Dict[str, Any],
    manifest: Dict[str, Any],
    current_round: int,
) -> WeightedRandomSampler | None:
    settings = configuration.get("adaptive", {}).get("replay", {})
    if not bool(settings.get("enabled", False)) or not records:
        return None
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
    configured_samples = int(settings.get("samples_per_epoch", 0))
    sample_count = configured_samples if configured_samples > 0 else len(records)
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
    difficulty_manifest: Dict[str, Any] | None = None,
    current_round: int = 0,
) -> Tuple[DataLoader, DataLoader]:
    """Build deterministic validation and optional hard-replay training."""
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
    common: Dict[str, Any] = {
        "num_workers": workers,
        "pin_memory": bool(
            use_cuda and configuration["hardware"]["pin_memory"]
        ),
        "collate_fn": collate_samples,
    }
    if workers > 0:
        common["persistent_workers"] = False
        common["prefetch_factor"] = 2
    sampler = _replay_sampler(
        training_records,
        configuration,
        difficulty_manifest or {},
        current_round,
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
