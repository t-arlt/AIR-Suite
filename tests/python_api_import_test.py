"""Verify that the public inference API imports without opening PyTorch."""

from __future__ import annotations

import os
import sys

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..")
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from air_inference import (
    InferenceConfig,
    InferenceEngine,
    InferenceResult,
    ModelSelectionConfig,
    run_inference,
)


def main() -> int:
    assert InferenceEngine is not None
    assert InferenceResult is not None
    assert ModelSelectionConfig is not None
    assert callable(run_inference)
    config = InferenceConfig.from_json(
        os.path.join(
            PROJECT_ROOT,
            "config",
            "inference_run.example.json",
        )
    )
    assert config.model.profile == "motion_artifact"
    assert config.gpu_ids == (0, 1)
    assert "torch" not in sys.modules
    print("AIR Inference Python API import test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
