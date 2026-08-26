"""Shared scientific and runtime core for AIR Trainer and AIR Inference."""

from air_core.batch_control import (
    batch_signature,
    initialize_batch_state,
    observe_vram_and_adjust,
)
from air_core.model_state import strip_module_prefix
from air_core.normalization import NormalizationPolicy
from air_core.performance import ResourceSampler, finalize_timing_profile
from air_core.selection import (
    SelectionProfile,
    get_selection_profile,
    list_selection_profiles,
)
from air_core.tasks import TaskSpec, get_task_spec, list_task_specs
from air_core.training_budget import (
    candidate_id,
    candidate_label,
    equal_cumulative_sample_budgets,
    equal_sample_budget,
)
from air_core.version import PROVENANCE_SCHEMA_VERSION, SUITE_VERSION

__all__ = [
    "NormalizationPolicy",
    "PROVENANCE_SCHEMA_VERSION",
    "ResourceSampler",
    "SUITE_VERSION",
    "SelectionProfile",
    "TaskSpec",
    "batch_signature",
    "candidate_id",
    "candidate_label",
    "equal_cumulative_sample_budgets",
    "equal_sample_budget",
    "finalize_timing_profile",
    "get_selection_profile",
    "get_task_spec",
    "initialize_batch_state",
    "list_selection_profiles",
    "list_task_specs",
    "observe_vram_and_adjust",
    "strip_module_prefix",
]
