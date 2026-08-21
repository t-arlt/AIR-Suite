"""Validate shared task, normalization, provenance and selection contracts."""

from __future__ import annotations

import math
import os
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

from air_core.normalization import NormalizationPolicy
from air_core.provenance import dataset_manifest_hash
from air_core.selection import rank_with_profile, selection_scores
from air_core.tasks import get_task_spec, list_task_specs


@dataclass
class MetricRecord:
    model_id: str
    task: str
    validation_loss: float
    psnr: float
    ssim: float
    mae: float
    edge_error: float
    gradient_error: float
    mask_dice: float
    checkpoint_type: str = "best"
    epoch: int = 1


def main() -> int:
    specs = list_task_specs()
    assert {item.name for item in specs} == {
        "denoising",
        "motion_artifact",
        "ring_artifact",
    }
    assert get_task_spec("denoising").output_channels == 2
    policy = NormalizationPolicy(
        mode="percentile",
        percentile_low=1.0,
        percentile_high=99.0,
        source="trainer_real_preview",
    )
    array = np.arange(100, dtype=np.uint16).reshape(10, 10)
    normalized, scale = policy.normalize(array)
    restored = policy.restore(normalized, array, scale)
    assert normalized.dtype == np.float32
    assert restored.dtype == array.dtype
    assert policy.to_dict()["source"] == "trainer_real_preview"
    trainer_policy = NormalizationPolicy.from_trainer_configuration(
        {
            "training": {
                "normalization": "dtype",
                "percentile_low": 0.5,
                "percentile_high": 99.5,
                "reinterpret_signed_8bit_as_uint8": True,
            },
            "preview": {
                "real_normalization": "percentile",
                "real_percentile_low": 1.0,
                "real_percentile_high": 99.0,
            },
        },
        use_real_preview=False,
    )
    assert trainer_policy.mode == "dtype"
    assert trainer_policy.source == "trainer_training"

    records = [
        MetricRecord(
            "a",
            "denoising",
            0.10,
            30.0,
            0.90,
            0.04,
            0.08,
            0.09,
            0.70,
        ),
        MetricRecord(
            "b",
            "denoising",
            0.12,
            29.0,
            0.94,
            0.05,
            0.03,
            0.04,
            0.72,
        ),
        MetricRecord(
            "legacy",
            "denoising",
            0.08,
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
            float("nan"),
        ),
    ]
    scores = selection_scores(records, "microstructure")
    assert all(math.isfinite(value) for value in scores.values())
    assert scores["legacy"] < 1.0
    ranked = rank_with_profile(records, "microstructure")
    assert ranked[0].model_id == "b"

    inference_imports = "\n".join(
        source.read_text(encoding="utf-8")
        for source in (PROJECT_ROOT / "air_inference").rglob("*.py")
    )
    assert "from air_trainer" not in inference_imports
    assert "import air_trainer" not in inference_imports

    with tempfile.TemporaryDirectory(prefix="air_core_manifest_") as temp:
        image = os.path.join(temp, "image.tif")
        gt = os.path.join(temp, "gt.tif")
        first = dataset_manifest_hash(
            [{"identifier": "sample", "image": image, "gt": gt}]
        )
        second = dataset_manifest_hash(
            [{"identifier": "sample", "image": image, "gt": gt}]
        )
        assert first == second

    print("AIR shared-core contract test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
