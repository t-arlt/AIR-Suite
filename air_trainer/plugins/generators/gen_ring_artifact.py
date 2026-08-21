# -*- coding: utf-8 -*-
"""Synthetic ring-artifact generator based on the clean-image backend."""

from __future__ import annotations

import gc
import math
import os
import random
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from air_trainer.plugins.generators.gen_denoising import (
    Generator as CleanImageGenerator,
)
from air_trainer.plugins.generators.gen_denoising import (
    _save_json,
    _statistics,
    _to_dtype,
    _write_tiff,
)
from air_trainer.plugins.generators.gen_denoising import (
    get_default_parameters as clean_default_parameters,
)

PLUGIN_INFO: Dict[str, Any] = {
    "name": "ring_artifact_ct",
    "display_name": "CT Ring Artifact",
    "version": "1.0",
    "tasks": ["ring_artifact"],
    "description": (
        "Creates structured clean images and adds detector-like concentric "
        "ring artifacts, partial arcs and weak white noise."
    ),
}

LogFunction = Callable[[str], None]


def get_default_parameters() -> Dict[str, Any]:
    """Return editable clean-image and ring-artifact parameters."""
    source = clean_default_parameters()
    ignored_prefixes = (
        "white_noise_",
        "pink_noise_",
        "hot_pixel_",
        "noise_mask_",
    )
    values = {
        key: value
        for key, value in source.items()
        if not key.startswith(ignored_prefixes)
    }
    values.update(
        {
            "prefix": "ring_",
            "adaptive_enabled": False,
            "focused_generation_probability": 0.70,
            "focused_parameter_std_fraction": 0.15,
            "image_size_mode": "fixed",
            "image_sizes": [[512, 512], [768, 768], [1024, 1024]],
            "include_2500_size": False,
            "ring_count": 10,
            "ring_count_jitter": 0,
            "ring_radius_min_percent": 8.0,
            "ring_radius_max_percent": 90.0,
            "ring_intensity_fraction": 0.30,
            "ring_intensity_jitter_fraction": 0.08,
            "ring_width_pixels": 5.0,
            "ring_width_jitter_pixels": 1.0,
            "ring_arc_span_degrees": 90.0,
            "ring_full_circle_probability": 0.65,
            "ring_angular_modulation": 0.18,
            "ring_radial_wobble_pixels": 0.75,
            "ring_polarity": "bright",
            "ring_dark_probability": 0.20,
            "paired_band_probability": 0.35,
            "paired_band_offset_pixels": 2.0,
            "center_shift_enabled": False,
            "center_shift_max_pixels": 0.0,
            "white_noise_enabled": True,
            "white_noise_std_min": 0.002,
            "white_noise_std_max": 0.015,
            "gt_mask_min_contrast": 0.025,
            "gt_mask_percentile": 55.0,
        }
    )
    return values


class Generator(CleanImageGenerator):
    """Generate clean GT images and matching ring-corrupted inputs."""

    def __init__(self, parameters: Optional[Dict[str, Any]] = None) -> None:
        values = get_default_parameters()
        if parameters:
            values.update(parameters)
        super().__init__(values)

    @staticmethod
    def _clip(value: float, minimum: float, maximum: float) -> float:
        return float(np.clip(value, minimum, maximum))

    def _choose_size(self) -> Tuple[int, int]:
        mode = str(self.parameters.get("image_size_mode", "fixed")).lower()
        if mode != "random_list":
            return (
                max(32, int(self.parameters.get("height", 512))),
                max(32, int(self.parameters.get("width", 512))),
            )
        candidates: List[Tuple[int, int]] = []
        for item in self.parameters.get("image_sizes", []):
            if not isinstance(item, (list, tuple)) or len(item) != 2:
                continue
            try:
                height = max(32, int(item[0]))
                width = max(32, int(item[1]))
            except (TypeError, ValueError):
                continue
            candidates.append((height, width))
        if bool(self.parameters.get("include_2500_size", False)):
            candidates.append((2500, 2500))
        if not candidates:
            candidates = [(512, 512)]
        return random.choice(candidates)

    def _clean_at_size(
        self,
        height: int,
        width: int,
        micro_count: int,
    ) -> np.ndarray:
        previous_height = self.parameters.get("height", 512)
        previous_width = self.parameters.get("width", 512)
        try:
            self.parameters["height"] = int(height)
            self.parameters["width"] = int(width)
            return self._clean_image(micro_count).astype(np.float32)
        finally:
            self.parameters["height"] = previous_height
            self.parameters["width"] = previous_width

    def _sample_parameters(self, policy: Dict[str, Any]) -> Dict[str, Any]:
        adaptive = bool(self.parameters.get("adaptive_enabled", False))
        difficulty = self._clip(
            float(policy.get("difficulty", 0.35)) if adaptive else 0.35,
            0.0,
            1.0,
        )
        focused = adaptive and bool(policy) and random.random() < float(
            self.parameters.get("focused_generation_probability", 0.70)
        )
        std_fraction = max(
            0.0,
            float(
                self.parameters.get(
                    "focused_parameter_std_fraction",
                    0.15,
                )
            ),
        )

        def sample_value(
            policy_key: str,
            base_key: str,
            lower: float,
            upper: float,
        ) -> float:
            base = float(self.parameters[base_key])
            if not focused:
                if not adaptive:
                    return self._clip(base, lower, upper)
                scale = 0.65 + 0.70 * difficulty
                return self._clip(base * scale, lower, upper)
            center = float(policy.get(policy_key, base))
            deviation = max(1e-8, (upper - lower) * std_fraction)
            return self._clip(
                float(np.random.normal(center, deviation)),
                lower,
                upper,
            )

        ring_count = int(
            round(
                sample_value(
                    "ring_count_mean",
                    "ring_count",
                    1.0,
                    100.0,
                )
            )
        )
        jitter = max(0, int(self.parameters.get("ring_count_jitter", 0)))
        if jitter:
            ring_count += random.randint(-jitter, jitter)
        ring_count = max(1, ring_count)
        intensity = sample_value(
            "ring_intensity_fraction_mean",
            "ring_intensity_fraction",
            0.0,
            2.0,
        )
        width = sample_value(
            "ring_width_pixels_mean",
            "ring_width_pixels",
            0.25,
            64.0,
        )
        shift = sample_value(
            "ring_center_shift_pixels_mean",
            "center_shift_max_pixels",
            0.0,
            512.0,
        )
        white_std = sample_value(
            "white_noise_std_mean",
            "white_noise_std_max",
            0.0,
            0.25,
        )
        if not bool(self.parameters.get("white_noise_enabled", True)):
            white_std = 0.0
        micro_min = max(
            0,
            int(self.parameters.get("micro_structure_count_min", 120)),
        )
        micro_max = max(
            micro_min,
            int(self.parameters.get("micro_structure_count_max", 700)),
        )
        micro_count = random.randint(micro_min, micro_max)
        return {
            "generation_mode": "focused" if focused else "exploration",
            "difficulty": difficulty,
            "ring_count": ring_count,
            "ring_intensity_fraction": intensity,
            "ring_width_pixels": width,
            "center_shift_max_pixels": shift,
            "white_noise_std": white_std,
            "micro_structure_count": micro_count,
            "images_per_series": random.randint(
                int(self.parameters.get("images_per_series_min", 12)),
                int(self.parameters.get("images_per_series_max", 24)),
            ),
        }

    @staticmethod
    def _angular_window(
        theta: np.ndarray,
        center: float,
        span_radians: float,
    ) -> np.ndarray:
        if span_radians >= 2.0 * math.pi - 1e-6:
            return np.ones_like(theta, dtype=np.float32)
        difference = np.arctan2(
            np.sin(theta - center),
            np.cos(theta - center),
        )
        normalized = np.abs(difference) / max(span_radians / 2.0, 1e-6)
        window = np.zeros_like(theta, dtype=np.float32)
        inside = normalized <= 1.0
        window[inside] = (
            0.5 + 0.5 * np.cos(np.pi * normalized[inside])
        ).astype(np.float32)
        return window

    def _ring_pattern(
        self,
        clean: np.ndarray,
        parameters: Dict[str, Any],
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        height, width = clean.shape
        base_center_x = (width - 1.0) / 2.0
        base_center_y = (height - 1.0) / 2.0
        shift_max = float(parameters["center_shift_max_pixels"])
        if not bool(self.parameters.get("center_shift_enabled", False)):
            shift_max = 0.0
        shift_x = float(np.random.uniform(-shift_max, shift_max))
        shift_y = float(np.random.uniform(-shift_max, shift_max))
        center_x = base_center_x + shift_x
        center_y = base_center_y + shift_y
        y_coord, x_coord = np.mgrid[0:height, 0:width]
        x_delta = x_coord.astype(np.float32) - center_x
        y_delta = y_coord.astype(np.float32) - center_y
        radius_map = np.sqrt(x_delta**2 + y_delta**2)
        theta = np.arctan2(y_delta, x_delta)
        maximum_radius = min(height, width) / 2.0
        minimum_radius = maximum_radius * self._clip(
            float(self.parameters.get("ring_radius_min_percent", 8.0))
            / 100.0,
            0.0,
            1.0,
        )
        maximum_selected_radius = maximum_radius * self._clip(
            float(self.parameters.get("ring_radius_max_percent", 90.0))
            / 100.0,
            0.0,
            1.5,
        )
        maximum_selected_radius = max(
            minimum_radius + 1.0,
            maximum_selected_radius,
        )
        mean_brightness = max(float(np.mean(clean)), 1e-4)
        base_amplitude = (
            mean_brightness * float(parameters["ring_intensity_fraction"])
        )
        artifact = np.zeros_like(clean, dtype=np.float32)
        radii = np.linspace(
            minimum_radius,
            maximum_selected_radius,
            int(parameters["ring_count"]),
            dtype=np.float32,
        )
        if radii.size > 1:
            spacing = (maximum_selected_radius - minimum_radius) / (
                radii.size - 1
            )
            radii += np.random.uniform(
                -0.22 * spacing,
                0.22 * spacing,
                size=radii.size,
            ).astype(np.float32)
        width_jitter = max(
            0.0,
            float(self.parameters.get("ring_width_jitter_pixels", 1.0)),
        )
        intensity_jitter = max(
            0.0,
            float(
                self.parameters.get(
                    "ring_intensity_jitter_fraction",
                    0.08,
                )
            ),
        )
        angular_modulation = self._clip(
            float(self.parameters.get("ring_angular_modulation", 0.18)),
            0.0,
            1.0,
        )
        wobble_max = max(
            0.0,
            float(self.parameters.get("ring_radial_wobble_pixels", 0.75)),
        )
        arc_degrees = self._clip(
            float(self.parameters.get("ring_arc_span_degrees", 90.0)),
            1.0,
            360.0,
        )
        full_probability = self._clip(
            float(self.parameters.get("ring_full_circle_probability", 0.65)),
            0.0,
            1.0,
        )
        polarity_mode = str(
            self.parameters.get("ring_polarity", "bright")
        ).lower()
        dark_probability = self._clip(
            float(self.parameters.get("ring_dark_probability", 0.20)),
            0.0,
            1.0,
        )
        paired_probability = self._clip(
            float(self.parameters.get("paired_band_probability", 0.35)),
            0.0,
            1.0,
        )
        paired_offset = max(
            0.0,
            float(self.parameters.get("paired_band_offset_pixels", 2.0)),
        )
        effective_widths: List[float] = []
        effective_amplitudes: List[float] = []
        for ring_index, base_radius in enumerate(radii):
            local_width = max(
                0.25,
                float(
                    np.random.normal(
                        float(parameters["ring_width_pixels"]),
                        width_jitter,
                    )
                ),
            )
            sigma = max(0.15, local_width / 2.355)
            phase = float(np.random.uniform(-math.pi, math.pi))
            harmonic = random.randint(1, 4)
            wobble = float(np.random.uniform(0.0, wobble_max))
            local_radius = base_radius + wobble * np.sin(
                harmonic * theta + phase
            )
            radial = np.exp(
                -0.5 * ((radius_map - local_radius) / sigma) ** 2
            ).astype(np.float32)
            if random.random() < full_probability:
                angular = np.ones_like(radial, dtype=np.float32)
            else:
                angular = self._angular_window(
                    theta,
                    float(np.random.uniform(-math.pi, math.pi)),
                    math.radians(arc_degrees),
                )
            modulation_phase = float(
                np.random.uniform(-math.pi, math.pi)
            )
            modulation = 1.0 + angular_modulation * np.sin(
                (ring_index % 5 + 1) * theta + modulation_phase
            )
            local_amplitude = base_amplitude * float(
                np.random.uniform(
                    max(0.0, 1.0 - intensity_jitter),
                    1.0 + intensity_jitter,
                )
            )
            if polarity_mode == "dark":
                local_amplitude *= -1.0
            elif polarity_mode == "mixed" and random.random() < dark_probability:
                local_amplitude *= -1.0
            artifact += (
                local_amplitude * radial * angular * modulation
            ).astype(np.float32)
            if random.random() < paired_probability and paired_offset > 0.0:
                paired = np.exp(
                    -0.5
                    * (
                        (radius_map - (local_radius + paired_offset))
                        / sigma
                    )
                    ** 2
                ).astype(np.float32)
                artifact -= (
                    0.35 * local_amplitude * paired * angular * modulation
                ).astype(np.float32)
            effective_widths.append(local_width)
            effective_amplitudes.append(local_amplitude)
        corrupted = clean + artifact
        white_std = float(parameters["white_noise_std"])
        if white_std > 0.0:
            minimum_std = max(
                0.0,
                float(self.parameters.get("white_noise_std_min", 0.002)),
            )
            standard_deviation = float(
                np.random.uniform(minimum_std, max(minimum_std, white_std))
            )
            corrupted += np.random.normal(
                0.0,
                standard_deviation,
                size=clean.shape,
            ).astype(np.float32)
        else:
            standard_deviation = 0.0
        corrupted = np.clip(corrupted, 0.0, 1.0).astype(np.float32)
        return corrupted, {
            "ring_center_x": center_x,
            "ring_center_y": center_y,
            "ring_center_shift_x": shift_x,
            "ring_center_shift_y": shift_y,
            "ring_center_shift_pixels": float(math.hypot(shift_x, shift_y)),
            "ring_radius_min_pixels": float(minimum_radius),
            "ring_radius_max_pixels": float(maximum_selected_radius),
            "ring_width_pixels": float(np.mean(effective_widths)),
            "ring_intensity_fraction": float(
                parameters["ring_intensity_fraction"]
            ),
            "ring_amplitude_mean": float(np.mean(effective_amplitudes)),
            "ring_artifact_mae": float(np.mean(np.abs(corrupted - clean))),
            "white_noise_std": standard_deviation,
        }

    def _gt_mask(self, clean: np.ndarray) -> np.ndarray:
        border = np.concatenate(
            (
                clean[0, :],
                clean[-1, :],
                clean[:, 0],
                clean[:, -1],
            )
        )
        background = float(np.median(border))
        contrast = np.abs(clean - background)
        percentile = self._clip(
            float(self.parameters.get("gt_mask_percentile", 55.0)),
            0.0,
            100.0,
        )
        threshold = max(
            float(self.parameters.get("gt_mask_min_contrast", 0.025)),
            float(np.percentile(contrast, percentile)),
        )
        mask = contrast >= threshold
        if not np.any(mask):
            mask = np.ones_like(clean, dtype=bool)
        return mask.astype(np.float32)

    def generate_series(
        self,
        paths: Dict[str, str],
        sample_index: int,
        cycle: int,
        policy: Dict[str, Any],
        stop_event: Any,
        log: LogFunction,
    ) -> int:
        """Generate one clean/ring-corrupted TIFF series."""
        parameters = self._sample_parameters(policy)
        count = int(parameters["images_per_series"])
        log(
            "Ring-artifact generator: "
            f"mode={parameters['generation_mode']}, "
            f"rings={parameters['ring_count']}, "
            f"intensity={parameters['ring_intensity_fraction']:.3f}, "
            f"width={parameters['ring_width_pixels']:.2f}px, "
            f"difficulty={parameters['difficulty']:.2f}, images={count}."
        )
        valid_dtypes = [
            str(value).lower().strip()
            for value in self.parameters.get("output_dtypes", [])
            if str(value).lower().strip()
            in {"uint8", "uint16", "float32"}
        ]
        if not valid_dtypes:
            valid_dtypes = ["uint8"]
        saved = 0
        for image_index in range(count):
            if stop_event.is_set():
                break
            height, width = self._choose_size()
            clean = self._clean_at_size(
                height,
                width,
                int(parameters["micro_structure_count"]),
            )
            corrupted, ring_metadata = self._ring_pattern(
                clean,
                parameters,
            )
            mask = self._gt_mask(clean)
            identifier = (
                f"{self.parameters['prefix']}sample_{sample_index:05d}"
                f"_img{image_index:04d}"
            )
            dtype_name = random.choice(valid_dtypes)
            image_output = _to_dtype(corrupted, dtype_name)
            gt_output = _to_dtype(clean, dtype_name)
            mask_output = np.rint(mask * 255.0).astype(np.uint8)
            _write_tiff(
                os.path.join(paths["gt"], f"{identifier}_GT.tif"),
                gt_output,
            )
            _write_tiff(
                os.path.join(paths["mask"], f"{identifier}_MASK.tif"),
                mask_output,
            )
            metadata = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "task": "ring_artifact",
                "generator_backend": PLUGIN_INFO["name"],
                "cycle": cycle,
                "sample_idx": sample_index,
                "image_idx": image_index,
                "height": height,
                "width": width,
                "generation_mode": parameters["generation_mode"],
                "adaptive_enabled": bool(
                    self.parameters.get("adaptive_enabled", False)
                ),
                "difficulty": float(parameters["difficulty"]),
                "ring_count": int(parameters["ring_count"]),
                "ring_arc_span_degrees": float(
                    self.parameters.get("ring_arc_span_degrees", 90.0)
                ),
                "ring_radius_min_percent": float(
                    self.parameters.get("ring_radius_min_percent", 8.0)
                ),
                "ring_radius_max_percent": float(
                    self.parameters.get("ring_radius_max_percent", 90.0)
                ),
                "micro_structure_count": int(
                    parameters["micro_structure_count"]
                ),
                "synthetic_dtype": dtype_name,
                **ring_metadata,
                "image": _statistics(image_output),
                "gt": _statistics(gt_output),
                "mask_contains_ring_artifact": False,
                "mask_semantics": "ground_truth_structure_only",
            }
            _save_json(
                os.path.join(paths["json"], f"{identifier}.json"),
                metadata,
            )
            _write_tiff(
                os.path.join(paths["images"], f"{identifier}.tif"),
                image_output,
            )
            saved += 1
        gc.collect()
        return saved
