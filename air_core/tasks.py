"""Formal restoration-task definitions shared by Trainer and Inference."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

from air_core.version import TASK_SPEC_VERSION


@dataclass(frozen=True)
class TaskSpec:
    """Stable contract for one AIR restoration task."""

    name: str
    display_name: str
    description: str
    input_channels: int
    output_channels: int
    mask_channel_meaning: str
    restoration_channel_meaning: str
    default_loss: str
    default_selection_profile: str
    compatible_generators: Tuple[str, ...]
    output_prefix: str
    schema_version: str = TASK_SPEC_VERSION

    def to_dict(self) -> Dict[str, object]:
        """Return a JSON-compatible representation."""
        return {
            "name": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "input_channels": self.input_channels,
            "output_channels": self.output_channels,
            "mask_channel_meaning": self.mask_channel_meaning,
            "restoration_channel_meaning": self.restoration_channel_meaning,
            "default_loss": self.default_loss,
            "default_selection_profile": self.default_selection_profile,
            "compatible_generators": list(self.compatible_generators),
            "output_prefix": self.output_prefix,
            "schema_version": self.schema_version,
        }


_TASK_SPECS = {
    "denoising": TaskSpec(
        name="denoising",
        display_name="Denoising",
        description=(
            "Detail-preserving removal of white, pink and sparse impulse noise."
        ),
        input_channels=1,
        output_channels=2,
        mask_channel_meaning="Local noise or corruption probability",
        restoration_channel_meaning="Denoised grayscale image",
        default_loss="denoising_detail_preserving",
        default_selection_profile="microstructure",
        compatible_generators=(
            "noise_denoising",
            "noise_denoising_microstructures",
        ),
        output_prefix="denoise_",
    ),
    "motion_artifact": TaskSpec(
        name="motion_artifact",
        display_name="Motion-artifact correction",
        description=(
            "Correction of projection-inconsistency artifacts caused by "
            "translation, growth and subpixel vibration during tomography."
        ),
        input_channels=1,
        output_channels=2,
        mask_channel_meaning="Ground-truth object probability",
        restoration_channel_meaning="Motion-corrected grayscale image",
        default_loss="motion_composite",
        default_selection_profile="motion_artifact",
        compatible_generators=("motion_artifact_ct",),
        output_prefix="motion_",
    ),
    "ring_artifact": TaskSpec(
        name="ring_artifact",
        display_name="Ring-artifact correction",
        description=(
            "Removal of complete and partial concentric ring artifacts while "
            "preserving the clean object signal."
        ),
        input_channels=1,
        output_channels=2,
        mask_channel_meaning="Ground-truth object probability",
        restoration_channel_meaning="Ring-corrected grayscale image",
        default_loss="ring_composite",
        default_selection_profile="ring_artifact",
        compatible_generators=("ring_artifact_ct",),
        output_prefix="ring_",
    ),
}


def get_task_spec(name: str) -> TaskSpec:
    """Return the formal task contract or raise a clear error."""
    key = str(name).strip().lower()
    try:
        return _TASK_SPECS[key]
    except KeyError as exc:
        available = ", ".join(sorted(_TASK_SPECS))
        raise ValueError(
            f"Unknown AIR task '{name}'. Available tasks: {available}."
        ) from exc


def list_task_specs() -> Tuple[TaskSpec, ...]:
    """Return all task specifications in stable display order."""
    order = ("denoising", "motion_artifact", "ring_artifact")
    return tuple(_TASK_SPECS[name] for name in order)
