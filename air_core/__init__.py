"""Shared scientific and runtime core for AIR Trainer and AIR Inference."""

from air_core.model_state import strip_module_prefix
from air_core.normalization import NormalizationPolicy
from air_core.selection import (
    SelectionProfile,
    get_selection_profile,
    list_selection_profiles,
)
from air_core.tasks import TaskSpec, get_task_spec, list_task_specs
from air_core.version import PROVENANCE_SCHEMA_VERSION, SUITE_VERSION

__all__ = [
    "NormalizationPolicy",
    "PROVENANCE_SCHEMA_VERSION",
    "SUITE_VERSION",
    "SelectionProfile",
    "TaskSpec",
    "get_selection_profile",
    "get_task_spec",
    "list_selection_profiles",
    "list_task_specs",
    "strip_module_prefix",
]
