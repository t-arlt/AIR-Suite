"""Transparent multi-metric model-selection profiles."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


@dataclass(frozen=True)
class SelectionProfile:
    """Weighted model-ranking policy with explicit metric directions."""

    name: str
    display_name: str
    description: str
    weights: Mapping[str, float]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "weights": dict(self.weights),
        }


PROFILES: Dict[str, SelectionProfile] = {
    "general": SelectionProfile(
        "general",
        "General quality",
        "Balanced ranking across loss, PSNR, SSIM, MAE and structure metrics.",
        {
            "validation_loss": -0.30,
            "psnr": 0.20,
            "ssim": 0.25,
            "mae": -0.10,
            "edge_error": -0.08,
            "gradient_error": -0.04,
            "mask_dice": 0.03,
        },
    ),
    "microstructure": SelectionProfile(
        "microstructure",
        "Microstructure preservation",
        "Prioritizes structural similarity and edge/gradient preservation.",
        {
            "validation_loss": -0.15,
            "psnr": 0.12,
            "ssim": 0.28,
            "mae": -0.08,
            "edge_error": -0.20,
            "gradient_error": -0.12,
            "mask_dice": 0.05,
        },
    ),
    "conservative": SelectionProfile(
        "conservative",
        "Conservative restoration",
        "Favors low absolute error and stable validation performance.",
        {
            "validation_loss": -0.38,
            "psnr": 0.18,
            "ssim": 0.18,
            "mae": -0.18,
            "edge_error": -0.05,
            "gradient_error": -0.03,
        },
    ),
    "denoising": SelectionProfile(
        "denoising",
        "Denoising",
        "Balances fidelity, SSIM and fine-detail preservation.",
        {
            "validation_loss": -0.22,
            "psnr": 0.22,
            "ssim": 0.27,
            "mae": -0.10,
            "edge_error": -0.10,
            "gradient_error": -0.06,
            "mask_dice": 0.03,
        },
    ),
    "motion_artifact": SelectionProfile(
        "motion_artifact",
        "Motion-artifact correction",
        "Emphasizes structural consistency, edge quality and artifact masks.",
        {
            "validation_loss": -0.24,
            "psnr": 0.15,
            "ssim": 0.25,
            "mae": -0.08,
            "edge_error": -0.12,
            "gradient_error": -0.08,
            "mask_dice": 0.08,
        },
    ),
    "ring_artifact": SelectionProfile(
        "ring_artifact",
        "Ring-artifact correction",
        "Prioritizes structural fidelity and suppression of radial gradients.",
        {
            "validation_loss": -0.28,
            "psnr": 0.16,
            "ssim": 0.24,
            "mae": -0.08,
            "edge_error": -0.10,
            "gradient_error": -0.08,
            "mask_dice": 0.06,
        },
    ),
}


def get_selection_profile(name: str) -> SelectionProfile:
    """Return a profile by name with a general fallback."""
    return PROFILES.get(str(name).strip().lower(), PROFILES["general"])


def list_selection_profiles() -> Tuple[SelectionProfile, ...]:
    """Return profiles in stable GUI order."""
    order = (
        "general",
        "microstructure",
        "conservative",
        "denoising",
        "motion_artifact",
        "ring_artifact",
    )
    return tuple(PROFILES[name] for name in order)


def _metric_value(record: Any, metric: str) -> float:
    value = getattr(record, metric, float("nan"))
    try:
        return float(value)
    except (TypeError, ValueError):
        return float("nan")


def selection_scores(
    records: Sequence[Any],
    profile_name: str,
) -> Dict[str, float]:
    """Compute normalized 0..1 scores from available metrics only."""
    profile = get_selection_profile(profile_name)
    metric_ranges: Dict[str, Tuple[float, float]] = {}
    for metric in profile.weights:
        finite = [
            _metric_value(record, metric)
            for record in records
            if math.isfinite(_metric_value(record, metric))
        ]
        if finite:
            metric_ranges[metric] = (min(finite), max(finite))
    scores: Dict[str, float] = {}
    for record in records:
        weighted = 0.0
        total_weight = 0.0
        for metric, signed_weight in profile.weights.items():
            value = _metric_value(record, metric)
            if not math.isfinite(value) or metric not in metric_ranges:
                continue
            minimum, maximum = metric_ranges[metric]
            if maximum <= minimum:
                normalized = 1.0
            else:
                normalized = (value - minimum) / (maximum - minimum)
            if signed_weight < 0.0:
                normalized = 1.0 - normalized
            weight = abs(float(signed_weight))
            weighted += normalized * weight
            total_weight += weight
        available_score = (
            weighted / total_weight if total_weight > 0.0 else 0.0
        )
        possible_weight = sum(
            abs(float(value)) for value in profile.weights.values()
        )
        coverage = (
            total_weight / possible_weight if possible_weight > 0.0 else 0.0
        )
        score = available_score * coverage
        identity = str(getattr(record, "model_id", "")) or str(
            getattr(record, "checkpoint_path", id(record))
        )
        scores[identity] = float(score)
    return scores


def rank_with_profile(
    records: Sequence[Any],
    profile_name: str,
) -> List[Any]:
    """Rank by task and profile score, then deterministic tie breakers."""
    scores = selection_scores(records, profile_name)

    def key(record: Any) -> Tuple[Any, ...]:
        identity = str(getattr(record, "model_id", "")) or str(
            getattr(record, "checkpoint_path", id(record))
        )
        validation = _metric_value(record, "validation_loss")
        if not math.isfinite(validation):
            validation = float("inf")
        checkpoint_type = str(getattr(record, "checkpoint_type", ""))
        return (
            str(getattr(record, "task", "")),
            -scores.get(identity, 0.0),
            validation,
            0 if checkpoint_type == "best" else 1,
            -int(getattr(record, "epoch", 0)),
        )

    return sorted(records, key=key)
