"""PyTorch dataset for paired TIFF restoration data."""

from __future__ import annotations

import json
import os
import random
import time
from typing import Any, Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from air_trainer.core.dataset_index import SampleRecord
from air_trainer.core.tiff_io import normalize_array, read_tiff


def load_json_dict(path: str) -> Dict[str, Any]:
    """Load optional metadata without making a sample invalid."""
    if not path or not os.path.isfile(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


class RestorationDataset(Dataset):
    """Generic paired TIFF dataset for denoising and motion correction."""

    def __init__(
        self,
        records: Sequence[SampleRecord],
        configuration: Dict[str, Any],
        augment: bool,
        random_crop: bool,
        required_multiple: int = 32,
    ) -> None:
        self.records = list(records)
        self.configuration = configuration
        self.augment = augment
        self.random_crop = random_crop
        self.required_multiple = max(1, int(required_multiple))

    def __len__(self) -> int:
        return len(self.records)

    def _normalize(self, array: np.ndarray) -> np.ndarray:
        settings = self.configuration["training"]
        normalized, _scale = normalize_array(
            array,
            str(settings["normalization"]),
            float(settings["percentile_low"]),
            float(settings["percentile_high"]),
        )
        return normalized

    def _crop(
        self,
        image: np.ndarray,
        target: np.ndarray,
        mask: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        patch_size = int(self.configuration["training"]["patch_size"])
        height, width = image.shape
        if target.shape != image.shape or mask.shape != image.shape:
            raise ValueError(
                f"Shape-Mismatch: image={image.shape}, target={target.shape}, "
                f"mask={mask.shape}"
            )
        if patch_size <= 0:
            target_height = height - height % self.required_multiple
            target_width = width - width % self.required_multiple
        else:
            target_height = min(height, patch_size)
            target_width = min(width, patch_size)
            target_height -= target_height % self.required_multiple
            target_width -= target_width % self.required_multiple
        if target_height <= 0 or target_width <= 0:
            raise ValueError(
                f"Image is too small for the network: {image.shape}"
            )
        maximum_top = height - target_height
        maximum_left = width - target_width
        if self.random_crop:
            top = random.randint(0, maximum_top) if maximum_top > 0 else 0
            left = random.randint(0, maximum_left) if maximum_left > 0 else 0
        else:
            top = maximum_top // 2
            left = maximum_left // 2
        rows = slice(top, top + target_height)
        columns = slice(left, left + target_width)
        return image[rows, columns], target[rows, columns], mask[rows, columns]

    @staticmethod
    def _rotate(array: np.ndarray, angle: float, nearest: bool) -> np.ndarray:
        image = Image.fromarray(array.astype(np.float32), mode="F")
        resample = Image.NEAREST if nearest else Image.BILINEAR
        rotated = image.rotate(
            angle,
            resample=resample,
            expand=False,
            fillcolor=0.0,
        )
        return np.asarray(rotated, dtype=np.float32)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        transform_started = time.perf_counter()
        record = self.records[index]
        reinterpret = bool(
            self.configuration["training"].get(
                "reinterpret_signed_8bit_as_uint8",
                True,
            )
        )
        image_raw = read_tiff(record.image_path, reinterpret)
        target_raw = read_tiff(record.target_path, reinterpret)
        if image_raw.ndim != 2 or target_raw.ndim != 2:
            raise ValueError(
                f"Training expects 2-D TIFF planes: {record.identifier}"
            )
        image = self._normalize(image_raw)
        target = self._normalize(target_raw)
        if record.mask_path:
            mask_raw = read_tiff(record.mask_path, reinterpret)
            if mask_raw.ndim != 2:
                raise ValueError(f"Mask is not 2-D: {record.mask_path}")
            mask_float = np.asarray(mask_raw, dtype=np.float32)
            threshold = (
                float(np.min(mask_float)) + float(np.max(mask_float))
            ) / 2.0
            mask = (mask_float > threshold).astype(np.float32)
        else:
            threshold = float(
                self.configuration["training"]["mask_derive_threshold"]
            )
            mask = (np.abs(image - target) >= threshold).astype(np.float32)
        image, target, mask = self._crop(image, target, mask)
        if self.augment:
            strength = float(
                self.configuration["training"].get(
                    "augmentation_strength",
                    1.0,
                )
            )
            strength = float(np.clip(strength, 0.0, 1.0))
            if random.random() < 0.5 * strength:
                image = np.fliplr(image).copy()
                target = np.fliplr(target).copy()
                mask = np.fliplr(mask).copy()
            if random.random() < 0.5 * strength:
                image = np.flipud(image).copy()
                target = np.flipud(target).copy()
                mask = np.flipud(mask).copy()
            if random.random() < 0.20 * strength:
                angle = random.uniform(-10.0 * strength, 10.0 * strength)
                image = self._rotate(image, angle, nearest=False)
                target = self._rotate(target, angle, nearest=False)
                mask = self._rotate(mask, angle, nearest=True)
                mask = (mask > 0.5).astype(np.float32)
        return {
            "image": torch.from_numpy(image.copy()).unsqueeze(0),
            "target": torch.from_numpy(target.copy()).unsqueeze(0),
            "mask": torch.from_numpy(mask.copy()).unsqueeze(0),
            "id": record.identifier,
            "metadata": load_json_dict(record.json_path),
            "cpu_transform_seconds": (
                time.perf_counter() - transform_started
            ),
        }


def _pad_tensor_list(
    tensors: Sequence[torch.Tensor],
    value: float,
) -> torch.Tensor:
    maximum_height = max(tensor.shape[-2] for tensor in tensors)
    maximum_width = max(tensor.shape[-1] for tensor in tensors)
    padded = []
    for tensor in tensors:
        padded.append(
            F.pad(
                tensor,
                (
                    0,
                    maximum_width - tensor.shape[-1],
                    0,
                    maximum_height - tensor.shape[-2],
                ),
                value=value,
            )
        )
    return torch.stack(padded)


def collate_samples(batch: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Pad variable image sizes and retain metadata dictionaries."""
    valid = [item for item in batch if item is not None]
    if not valid:
        raise RuntimeError("The entire batch is invalid.")
    return {
        "image": _pad_tensor_list([item["image"] for item in valid], 0.0),
        "target": _pad_tensor_list([item["target"] for item in valid], 0.0),
        "mask": _pad_tensor_list([item["mask"] for item in valid], 0.0),
        "id": [item["id"] for item in valid],
        "metadata": [item["metadata"] for item in valid],
        "cpu_transform_seconds": float(
            sum(
                float(item.get("cpu_transform_seconds", 0.0))
                for item in valid
            )
        ),
    }
