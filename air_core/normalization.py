"""Serializable normalization policies shared by training and inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np

from air_core.tiff_io import normalize_array, restore_array


@dataclass(frozen=True)
class NormalizationPolicy:
    """Exact preprocessing contract stored with every AIR checkpoint."""

    mode: str = "percentile"
    percentile_low: float = 0.5
    percentile_high: float = 99.5
    reinterpret_signed_8bit_as_uint8: bool = True
    source: str = "checkpoint"

    def __post_init__(self) -> None:
        normalized = str(self.mode).lower().strip()
        if normalized not in {"dtype", "percentile"}:
            raise ValueError("Normalization mode must be dtype or percentile.")
        if float(self.percentile_high) <= float(self.percentile_low):
            raise ValueError(
                "Normalization percentile_high must exceed percentile_low."
            )
        object.__setattr__(self, "mode", normalized)

    def to_dict(self) -> Dict[str, Any]:
        """Return a JSON-compatible policy."""
        return {
            "mode": self.mode,
            "percentile_low": float(self.percentile_low),
            "percentile_high": float(self.percentile_high),
            "reinterpret_signed_8bit_as_uint8": bool(
                self.reinterpret_signed_8bit_as_uint8
            ),
            "source": self.source,
        }

    @classmethod
    def from_dict(
        cls,
        value: Optional[Dict[str, Any]],
        fallback: Optional["NormalizationPolicy"] = None,
    ) -> "NormalizationPolicy":
        """Build a policy from checkpoint data with a safe fallback."""
        base = fallback or cls()
        if not isinstance(value, dict):
            return base
        return cls(
            mode=str(value.get("mode", base.mode)),
            percentile_low=float(
                value.get("percentile_low", base.percentile_low)
            ),
            percentile_high=float(
                value.get("percentile_high", base.percentile_high)
            ),
            reinterpret_signed_8bit_as_uint8=bool(
                value.get(
                    "reinterpret_signed_8bit_as_uint8",
                    base.reinterpret_signed_8bit_as_uint8,
                )
            ),
            source=str(value.get("source", base.source)),
        )

    @classmethod
    def from_trainer_configuration(
        cls,
        configuration: Dict[str, Any],
        use_real_preview: bool = True,
    ) -> "NormalizationPolicy":
        """Capture the exact trainer preprocessing intended for real data."""
        training = configuration.get("training", {})
        preview = configuration.get("preview", {})
        if use_real_preview:
            return cls(
                mode=str(
                    preview.get(
                        "real_normalization",
                        training.get("normalization", "percentile"),
                    )
                ),
                percentile_low=float(
                    preview.get(
                        "real_percentile_low",
                        training.get("percentile_low", 0.5),
                    )
                ),
                percentile_high=float(
                    preview.get(
                        "real_percentile_high",
                        training.get("percentile_high", 99.5),
                    )
                ),
                reinterpret_signed_8bit_as_uint8=bool(
                    training.get("reinterpret_signed_8bit_as_uint8", True)
                ),
                source="trainer_real_preview",
            )
        return cls(
            mode=str(training.get("normalization", "dtype")),
            percentile_low=float(training.get("percentile_low", 0.5)),
            percentile_high=float(training.get("percentile_high", 99.5)),
            reinterpret_signed_8bit_as_uint8=bool(
                training.get("reinterpret_signed_8bit_as_uint8", True)
            ),
            source="trainer_training",
        )

    def normalize(
        self,
        array: np.ndarray,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Normalize an array using this exact policy."""
        return normalize_array(
            array,
            self.mode,
            self.percentile_low,
            self.percentile_high,
        )

    @staticmethod
    def restore(
        normalized: np.ndarray,
        reference: np.ndarray,
        scale: Dict[str, Any],
    ) -> np.ndarray:
        """Restore normalized data to the reference TIFF value domain."""
        return restore_array(normalized, reference, scale)
