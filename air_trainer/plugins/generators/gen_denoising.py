# -*- coding: utf-8 -*-
"""Synthetic denoising data generator plugin."""

from __future__ import annotations

import gc
import json
import math
import os
import random
from datetime import datetime
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

try:
    import tifffile
except Exception:
    tifffile = None

PLUGIN_INFO: Dict[str, Any] = {
    "name": "noise_denoising",
    "display_name": "Synthetic Denoising",
    "version": "2.0",
    "tasks": ["denoising"],
    "description": (
        "Creates structured clean images with 1-5 pixel details plus white, "
        "pink and hot-pixel noise."
    ),
}

LogFunction = Callable[[str], None]


def get_default_parameters() -> Dict[str, Any]:
    """Return editable generator defaults."""
    return {
        "prefix": "denoise_",
        "height": 512,
        "width": 512,
        "images_per_series_min": 12,
        "images_per_series_max": 24,
        "output_dtypes": ["uint8", "uint16", "float32"],
        "background_min": 0.03,
        "background_max": 0.80,
        "gradient_strength_max": 0.45,
        "smooth_field_strength_min": 0.05,
        "smooth_field_strength_max": 0.35,
        "smooth_sigma_min": 8.0,
        "smooth_sigma_max": 64.0,
        "shapes_min": 8,
        "shapes_max": 35,
        "lines_min": 4,
        "lines_max": 25,
        "texture_components_min": 2,
        "texture_components_max": 8,
        "texture_frequency_min": 1.0,
        "texture_frequency_max": 32.0,
        "texture_amplitude_max": 0.15,
        "contrast_min": 0.35,
        "contrast_max": 1.00,
        "micro_structure_count_min": 120,
        "micro_structure_count_max": 700,
        "micro_structure_size_min": 1,
        "micro_structure_size_max": 5,
        "micro_structure_contrast_min": 0.08,
        "micro_structure_contrast_max": 0.75,
        "micro_structure_dark_probability": 0.50,
        "micro_structure_line_probability": 0.35,
        "white_noise_enabled": True,
        "white_noise_probability": 0.95,
        "white_noise_std_min": 0.002,
        "white_noise_std_max": 0.120,
        "pink_noise_enabled": True,
        "pink_noise_probability": 0.85,
        "pink_noise_std_min": 0.002,
        "pink_noise_std_max": 0.100,
        "pink_noise_exponent_min": 0.80,
        "pink_noise_exponent_max": 1.20,
        "hot_pixel_enabled": True,
        "hot_pixel_probability": 0.90,
        "hot_pixel_density_min": 0.000005,
        "hot_pixel_density_max": 0.000500,
        "hot_pixel_amplitude_min": 0.40,
        "hot_pixel_amplitude_max": 1.00,
        "noise_mask_sigma_threshold": 2.50,
        "noise_mask_min_absolute": 0.025,
        "focused_generation_probability": 0.70,
        "focused_parameter_std_fraction": 0.15,
    }


def _save_json(path: str, data: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.tmp"
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=4, ensure_ascii=False)
    os.replace(temporary, path)


def _write_tiff(path: str, array: np.ndarray) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary = f"{path}.tmp"
    if tifffile is not None:
        tifffile.imwrite(temporary, array)
    else:
        Image.fromarray(array).save(
            temporary,
            format="TIFF",
            compression=None,
        )
    os.replace(temporary, path)


def _to_dtype(array: np.ndarray, dtype_name: str) -> np.ndarray:
    clipped = np.clip(array, 0.0, 1.0)
    if dtype_name == "uint8":
        return np.rint(clipped * 255.0).astype(np.uint8)
    if dtype_name == "uint16":
        return np.rint(clipped * 65535.0).astype(np.uint16)
    return clipped.astype(np.float32)


def _statistics(array: np.ndarray) -> Dict[str, float]:
    work = np.asarray(array, dtype=np.float64)
    center_y = work.shape[0] // 2
    center_x = work.shape[1] // 2
    return {
        "min": float(np.min(work)),
        "max": float(np.max(work)),
        "mean": float(np.mean(work)),
        "stddev": float(np.std(work)),
        "pxl_00": float(work[0, 0]),
        "pxl_mm": float(work[center_y, center_x]),
    }


class Generator:
    """Generate structured image pairs for denoising training."""

    def __init__(self, parameters: Optional[Dict[str, Any]] = None) -> None:
        self.parameters = get_default_parameters()
        if parameters:
            self.parameters.update(parameters)

    def _uniform(self, key_min: str, key_max: str) -> float:
        return float(
            np.random.uniform(
                float(self.parameters[key_min]),
                float(self.parameters[key_max]),
            )
        )

    @staticmethod
    def _unit(array: np.ndarray) -> np.ndarray:
        work = np.asarray(array, dtype=np.float32)
        minimum = float(np.min(work))
        maximum = float(np.max(work))
        if maximum <= minimum:
            return np.zeros_like(work)
        return (work - minimum) / (maximum - minimum)

    @staticmethod
    def _pink_noise(
        shape: Tuple[int, int],
        exponent: float,
    ) -> np.ndarray:
        white = np.random.normal(0.0, 1.0, size=shape)
        frequency_y = np.fft.fftfreq(shape[0])[:, None]
        frequency_x = np.fft.fftfreq(shape[1])[None, :]
        radius = np.sqrt(frequency_x**2 + frequency_y**2)
        radius = np.maximum(radius, 1.0 / max(shape))
        amplitude = radius ** (-0.5 * exponent)
        amplitude[0, 0] = 0.0
        noise = np.fft.ifft2(np.fft.fft2(white) * amplitude).real
        noise = noise.astype(np.float32)
        noise -= float(np.mean(noise))
        deviation = float(np.std(noise))
        if deviation > 1e-8:
            noise /= deviation
        return noise

    def _draw_structures(self, image: np.ndarray) -> np.ndarray:
        height, width = image.shape
        canvas = Image.fromarray(image.astype(np.float32), mode="F")
        draw = ImageDraw.Draw(canvas)
        shape_count = random.randint(
            int(self.parameters["shapes_min"]),
            int(self.parameters["shapes_max"]),
        )
        for _index in range(shape_count):
            x0 = random.randint(0, max(0, width - 2))
            y0 = random.randint(0, max(0, height - 2))
            x1 = random.randint(x0 + 1, width)
            y1 = random.randint(y0 + 1, height)
            value = random.random()
            if random.random() < 0.55:
                draw.ellipse((x0, y0, x1, y1), fill=value)
            else:
                draw.rectangle((x0, y0, x1, y1), fill=value)
        line_count = random.randint(
            int(self.parameters["lines_min"]),
            int(self.parameters["lines_max"]),
        )
        maximum_width = max(1, min(height, width) // 40)
        for _index in range(line_count):
            points = [
                (
                    random.randint(0, width - 1),
                    random.randint(0, height - 1),
                )
                for _point in range(random.randint(2, 5))
            ]
            draw.line(
                points,
                fill=random.random(),
                width=random.randint(1, maximum_width),
            )
        return np.asarray(canvas, dtype=np.float32)

    def _draw_micro_structures(
        self,
        image: np.ndarray,
        count: int,
    ) -> np.ndarray:
        """Add clean 1-5 pixel structures that must survive denoising."""
        height, width = image.shape
        result = np.asarray(image, dtype=np.float32).copy()
        size_min = max(1, int(self.parameters["micro_structure_size_min"]))
        size_max = max(
            size_min,
            int(self.parameters["micro_structure_size_max"]),
        )
        dark_probability = float(
            self.parameters["micro_structure_dark_probability"]
        )
        line_probability = float(
            self.parameters["micro_structure_line_probability"]
        )
        contrast_min = float(
            self.parameters["micro_structure_contrast_min"]
        )
        contrast_max = float(
            self.parameters["micro_structure_contrast_max"]
        )
        for _index in range(max(0, count)):
            size = random.randint(size_min, size_max)
            row = random.randint(0, max(0, height - 1))
            column = random.randint(0, max(0, width - 1))
            contrast = float(np.random.uniform(contrast_min, contrast_max))
            sign = -1.0 if random.random() < dark_probability else 1.0
            base = float(result[row, column])
            value = float(np.clip(base + sign * contrast, 0.0, 1.0))
            if random.random() < line_probability:
                horizontal = random.random() < 0.5
                direction = -1 if random.random() < 0.5 else 1
                for offset in range(size):
                    target_row = row + (0 if horizontal else direction * offset)
                    target_col = column + (direction * offset if horizontal else 0)
                    if 0 <= target_row < height and 0 <= target_col < width:
                        result[target_row, target_col] = value
            else:
                half = size // 2
                top = max(0, row - half)
                left = max(0, column - half)
                bottom = min(height, top + size)
                right = min(width, left + size)
                result[top:bottom, left:right] = value
        return result

    def _clean_image(self, micro_count: int) -> np.ndarray:
        height = int(self.parameters["height"])
        width = int(self.parameters["width"])
        y_coord, x_coord = np.mgrid[0:height, 0:width].astype(np.float32)
        x_norm = x_coord / max(1.0, width - 1.0)
        y_norm = y_coord / max(1.0, height - 1.0)
        background = self._uniform("background_min", "background_max")
        image = np.full((height, width), background, dtype=np.float32)
        angle = float(np.random.uniform(0.0, 2.0 * np.pi))
        gradient = (
            np.cos(angle) * (x_norm - 0.5)
            + np.sin(angle) * (y_norm - 0.5)
        )
        image += gradient * float(
            np.random.uniform(
                0.0,
                self.parameters["gradient_strength_max"],
            )
        )
        field = np.random.normal(0.0, 1.0, size=(height, width))
        field = gaussian_filter(
            field,
            sigma=self._uniform("smooth_sigma_min", "smooth_sigma_max"),
        )
        field = self._unit(field) - 0.5
        image += field * self._uniform(
            "smooth_field_strength_min",
            "smooth_field_strength_max",
        )
        components = random.randint(
            int(self.parameters["texture_components_min"]),
            int(self.parameters["texture_components_max"]),
        )
        for _index in range(components):
            frequency = self._uniform(
                "texture_frequency_min",
                "texture_frequency_max",
            )
            angle = float(np.random.uniform(0.0, 2.0 * np.pi))
            phase = float(np.random.uniform(0.0, 2.0 * np.pi))
            coordinate = np.cos(angle) * x_norm + np.sin(angle) * y_norm
            amplitude = float(
                np.random.uniform(
                    0.005,
                    self.parameters["texture_amplitude_max"],
                )
            )
            image += amplitude * np.sin(
                2.0 * np.pi * frequency * coordinate + phase
            )
        image = np.clip(self._draw_structures(image), 0.0, 1.0)
        center = float(np.mean(image))
        contrast = self._uniform("contrast_min", "contrast_max")
        image = np.clip(center + (image - center) * contrast, 0.0, 1.0)
        return self._draw_micro_structures(image, micro_count)

    def _sample_parameters(
        self,
        policy: Dict[str, Any],
    ) -> Dict[str, Any]:
        difficulty = float(np.clip(policy.get("difficulty", 0.35), 0.0, 1.0))
        focused = bool(policy) and random.random() < float(
            self.parameters["focused_generation_probability"]
        )
        std_fraction = float(
            self.parameters["focused_parameter_std_fraction"]
        )

        def focused_value(
            policy_key: str,
            minimum_key: str,
            maximum_key: str,
        ) -> float:
            minimum = float(self.parameters[minimum_key])
            maximum = float(self.parameters[maximum_key])
            default = minimum + (maximum - minimum) * difficulty
            center = float(policy.get(policy_key, default))
            deviation = max(1e-8, (maximum - minimum) * std_fraction)
            return float(
                np.clip(np.random.normal(center, deviation), minimum, maximum)
            )

        def difficulty_uniform(minimum_key: str, maximum_key: str) -> float:
            minimum = float(self.parameters[minimum_key])
            maximum = float(self.parameters[maximum_key])
            active_maximum = minimum + (maximum - minimum) * (
                0.20 + 0.80 * difficulty
            )
            return float(np.random.uniform(minimum, active_maximum))

        if focused:
            white_std = focused_value(
                "white_std_mean",
                "white_noise_std_min",
                "white_noise_std_max",
            )
            pink_std = focused_value(
                "pink_std_mean",
                "pink_noise_std_min",
                "pink_noise_std_max",
            )
            hot_density = focused_value(
                "hot_density_mean",
                "hot_pixel_density_min",
                "hot_pixel_density_max",
            )
            mode = "focused"
        else:
            white_std = difficulty_uniform(
                "white_noise_std_min",
                "white_noise_std_max",
            )
            pink_std = difficulty_uniform(
                "pink_noise_std_min",
                "pink_noise_std_max",
            )
            hot_density = difficulty_uniform(
                "hot_pixel_density_min",
                "hot_pixel_density_max",
            )
            mode = "exploration"
        micro_min = int(self.parameters["micro_structure_count_min"])
        micro_max = int(self.parameters["micro_structure_count_max"])
        micro_target = int(
            round(micro_min + (micro_max - micro_min) * difficulty)
        )
        policy_micro = policy.get("micro_structure_count_mean")
        if focused and isinstance(policy_micro, (int, float)):
            deviation = max(1.0, (micro_max - micro_min) * std_fraction)
            micro_target = int(
                np.clip(
                    np.random.normal(float(policy_micro), deviation),
                    micro_min,
                    micro_max,
                )
            )
        else:
            micro_target = random.randint(micro_min, max(micro_min, micro_target))
        use_white = bool(
            self.parameters.get("white_noise_enabled", True)
        ) and random.random() < float(
            self.parameters["white_noise_probability"]
        )
        use_pink = bool(
            self.parameters.get("pink_noise_enabled", True)
        ) and random.random() < float(
            self.parameters["pink_noise_probability"]
        )
        if not use_white and not use_pink:
            if bool(self.parameters.get("white_noise_enabled", True)):
                use_white = True
            elif bool(self.parameters.get("pink_noise_enabled", True)):
                use_pink = True
        use_hot = bool(
            self.parameters.get("hot_pixel_enabled", True)
        ) and random.random() < float(
            self.parameters["hot_pixel_probability"]
        )
        return {
            "generation_mode": mode,
            "difficulty": difficulty,
            "micro_structure_count": micro_target,
            "white_noise": use_white,
            "white_std": white_std if use_white else 0.0,
            "pink_noise": use_pink,
            "pink_std": pink_std if use_pink else 0.0,
            "pink_exponent": self._uniform(
                "pink_noise_exponent_min",
                "pink_noise_exponent_max",
            ),
            "hot_pixels": use_hot,
            "hot_density": hot_density if use_hot else 0.0,
            "hot_amplitude": self._uniform(
                "hot_pixel_amplitude_min",
                "hot_pixel_amplitude_max",
            ),
            "images_per_series": random.randint(
                int(self.parameters["images_per_series_min"]),
                int(self.parameters["images_per_series_max"]),
            ),
        }

    def _add_noise(
        self,
        clean: np.ndarray,
        parameters: Dict[str, Any],
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        perturbation = np.zeros_like(clean, dtype=np.float32)
        if parameters["white_noise"]:
            perturbation += np.random.normal(
                0.0,
                parameters["white_std"],
                size=clean.shape,
            ).astype(np.float32)
        if parameters["pink_noise"]:
            perturbation += self._pink_noise(
                clean.shape,
                parameters["pink_exponent"],
            ) * float(parameters["pink_std"])
        noisy = clean + perturbation
        hot_mask = np.zeros_like(clean, dtype=bool)
        hot_count = 0
        if parameters["hot_pixels"]:
            hot_count = max(
                1,
                int(round(clean.size * parameters["hot_density"])),
            )
            indices = np.random.choice(
                clean.size,
                size=min(hot_count, clean.size),
                replace=False,
            )
            hot_mask.flat[indices] = True
            amplitudes = np.random.uniform(
                self.parameters["hot_pixel_amplitude_min"],
                parameters["hot_amplitude"],
                size=len(indices),
            )
            noisy.flat[indices] += amplitudes
        noisy = np.clip(noisy, 0.0, 1.0).astype(np.float32)
        absolute_noise = np.abs(noisy - clean)
        estimated_sigma = math.sqrt(
            float(parameters["white_std"]) ** 2
            + float(parameters["pink_std"]) ** 2
        )
        threshold = max(
            float(self.parameters["noise_mask_min_absolute"]),
            float(self.parameters["noise_mask_sigma_threshold"])
            * estimated_sigma,
        )
        mask = (absolute_noise >= threshold) | hot_mask
        return noisy, mask.astype(np.float32), {
            "estimated_noise_sigma": estimated_sigma,
            "noise_mask_threshold": threshold,
            "hot_pixel_count": hot_count,
            "noise_mae": float(np.mean(absolute_noise)),
            "noise_std": float(np.std(noisy - clean)),
        }

    def generate_series(
        self,
        paths: Dict[str, str],
        sample_index: int,
        cycle: int,
        policy: Dict[str, Any],
        stop_event: Any,
        log: LogFunction,
    ) -> int:
        """Generate one complete data series."""
        parameters = self._sample_parameters(policy)
        count = int(parameters["images_per_series"])
        log(
            "Denoising generator: "
            f"mode={parameters['generation_mode']}, "
            f"white={parameters['white_std']:.4f}, "
            f"pink={parameters['pink_std']:.4f}, "
            f"hot={parameters['hot_density']:.6f}, "
            f"micro={parameters['micro_structure_count']}, "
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
            clean = self._clean_image(
                int(parameters["micro_structure_count"])
            ).astype(np.float32)
            noisy, mask, statistics = self._add_noise(clean, parameters)
            identifier = (
                f"{self.parameters['prefix']}sample_{sample_index:05d}"
                f"_img{image_index:04d}"
            )
            dtype_name = random.choice(valid_dtypes)
            image_output = _to_dtype(noisy, dtype_name)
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
                "task": "denoising",
                "generator_backend": PLUGIN_INFO["name"],
                "cycle": cycle,
                "sample_idx": sample_index,
                "image_idx": image_index,
                "generation_mode": parameters["generation_mode"],
                "difficulty": float(parameters["difficulty"]),
                "micro_structure_count": int(
                    parameters["micro_structure_count"]
                ),
                "micro_structure_size_min": int(
                    self.parameters["micro_structure_size_min"]
                ),
                "micro_structure_size_max": int(
                    self.parameters["micro_structure_size_max"]
                ),
                "white_std": float(parameters["white_std"]),
                "pink_std": float(parameters["pink_std"]),
                "pink_exponent": float(parameters["pink_exponent"]),
                "hot_density": float(parameters["hot_density"]),
                "hot_amplitude": float(parameters["hot_amplitude"]),
                "synthetic_dtype": dtype_name,
                **statistics,
                "image": _statistics(image_output),
                "gt": _statistics(gt_output),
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
