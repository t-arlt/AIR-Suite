"""Shared lightweight string constants for AIR Trainer."""

from air_core.tasks import list_task_specs

TASK_DENOISING = "denoising"
TASK_MOTION = "motion_artifact"
TASK_RING = "ring_artifact"

DATA_MODE_EXISTING = "existing"
DATA_MODE_EXISTING_GENERATE = "existing_generate"
DATA_MODE_GENERATE = "generate"

TASK_LABELS = {
    spec.name: spec.display_name
    for spec in list_task_specs()
}

DATA_MODE_LABELS = {
    DATA_MODE_EXISTING: "Use existing training data",
    DATA_MODE_EXISTING_GENERATE: (
        "Use existing data and generate additional data"
    ),
    DATA_MODE_GENERATE: "Generate a new training dataset",
}

EXISTING_DATA_MODES = {
    DATA_MODE_EXISTING,
    DATA_MODE_EXISTING_GENERATE,
}

GENERATION_DATA_MODES = {
    DATA_MODE_EXISTING_GENERATE,
    DATA_MODE_GENERATE,
}
