# -*- coding: utf-8 -*-
"""Synthetic CT motion-artifact generator plugin."""

from __future__ import annotations

import gc
import json
import os
import random
from datetime import datetime
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
from scipy.ndimage import binary_fill_holes

try:
    from numba import njit, prange
except Exception as exc:
    raise RuntimeError(
        "gen_motion_artifact.py requires the numba package."
    ) from exc

try:
    import tifffile
except Exception:
    tifffile = None

PLUGIN_INFO: Dict[str, Any] = {
    "name": "motion_artifact_ct",
    "display_name": "CT Motion Artifact",
    "version": "1.2",
    "tasks": ["motion_artifact"],
    "description": (
        "Creates moving ellipsoid projections and reconstructs them with FBP."
    ),
}

LogFunction = Callable[[str], None]


def get_default_parameters() -> Dict[str, Any]:
    """Return editable CT generator defaults."""
    return {
        "prefix": "motion_",
        "nx": 512,
        "ny": 512,
        "nt": 9,
        "n_angles": 960,
        "detector_count": 256,
        "i0": 50000.0,
        "fbp_filter": "hann",
        "fbp_normalization": True,
        "output_dtype": "uint8",
        "base_radii_min": 0.05,
        "base_radii_max": 0.60,
        "base_radii_spread": 0.05,
        "radius_exponential_scale": 0.10,
        "move_amp_max": 0.03,
        "scale_amp_max": 0.15,
        "minimum_radius_for_motion": 0.05,
        "move_exponential_scale": 0.15,
        "scale_exponential_scale": 0.25,
        "vibration_enabled": True,
        "vibration_max_pixels": 3.0,
        "vibration_frequency_min": 1.0,
        "vibration_frequency_max": 6.0,
        "gt_reference_phase": "middle",
        "gt_inner_fraction": 254.0 / 255.0,
        "minimum_slice_pixels": 20,
        "poisson_noise": True,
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
    if dtype_name == "uint16":
        return np.rint(clipped * 65535.0).astype(np.uint16)
    if dtype_name == "float32":
        return clipped.astype(np.float32)
    return np.rint(clipped * 255.0).astype(np.uint8)


@njit(parallel=True)
def _radon(
    image: np.ndarray,
    angles: np.ndarray,
    detector_count: int,
) -> np.ndarray:
    n_rows, n_cols = image.shape
    if n_rows != n_cols:
        raise ValueError("Radon input must be square.")
    detector_step = 2.0 / detector_count
    coordinates = np.linspace(-1.0, 1.0, n_rows)
    sinogram = np.zeros((detector_count, angles.shape[0]), np.float64)
    for angle_index in prange(angles.shape[0]):
        cosine = np.cos(angles[angle_index])
        sine = np.sin(angles[angle_index])
        for row in range(n_rows):
            for column in range(n_cols):
                value = image[row, column]
                if value == 0.0:
                    continue
                position = (
                    coordinates[row] * cosine
                    + coordinates[column] * sine
                )
                detector = int((position + 1.0) / detector_step)
                if 0 <= detector < detector_count:
                    sinogram[detector, angle_index] += value
    return sinogram


@njit(parallel=True)
def _backproject(
    sinogram: np.ndarray,
    angles: np.ndarray,
    image_size: int,
) -> np.ndarray:
    detector_count, angle_count = sinogram.shape
    detector_step = 2.0 / detector_count
    coordinates = np.linspace(-1.0, 1.0, image_size)
    image = np.zeros((image_size, image_size), np.float64)
    for row in prange(image_size):
        for column in range(image_size):
            value = 0.0
            for angle_index in range(angle_count):
                position = (
                    coordinates[row] * np.cos(angles[angle_index])
                    + coordinates[column] * np.sin(angles[angle_index])
                )
                detector = int((position + 1.0) / detector_step)
                if 0 <= detector < detector_count:
                    value += sinogram[detector, angle_index]
            image[row, column] = value
    return image


def _filter(detector_count: int, name: str) -> np.ndarray:
    frequencies = np.fft.rfftfreq(detector_count)
    omega = np.abs(frequencies)
    filters = {
        "ramp": omega,
        "shepp-logan": omega * np.sinc(frequencies / 2.0),
        "cosine": omega * np.cos(np.pi * frequencies / 2.0),
        "hann": omega * (0.5 + 0.5 * np.cos(np.pi * frequencies)),
        "hamming": omega * (
            0.54 + 0.46 * np.cos(np.pi * frequencies)
        ),
    }
    return filters.get(name.lower(), filters["hann"])


def _fbp(
    sinogram: np.ndarray,
    angles: np.ndarray,
    image_size: int,
    filter_name: str,
    normalize: bool,
) -> np.ndarray:
    detector_count = sinogram.shape[0]
    spectrum = np.fft.rfft(sinogram, axis=0)
    spectrum *= _filter(detector_count, filter_name)[:, None]
    filtered = np.fft.irfft(spectrum, n=detector_count, axis=0)
    reconstruction = _backproject(filtered, angles, image_size)
    if normalize:
        reconstruction *= np.pi / (2.0 * max(1, len(angles)))
    return reconstruction


def _poisson(sinogram: np.ndarray, intensity_zero: float) -> np.ndarray:
    projection = np.clip(sinogram, 0.0, None)
    intensity = intensity_zero * np.exp(-projection)
    noisy = np.maximum(np.random.poisson(intensity), 1.0)
    return -np.log(noisy / intensity_zero)


def _ellipsoid_slice(
    nx: int,
    ny: int,
    z_coordinate: float,
    radii: Sequence[float],
    center: Sequence[float],
) -> np.ndarray:
    radius_x, radius_y, radius_z = radii
    center_x, center_y, center_z = center
    z_term = ((z_coordinate - center_z) / radius_z) ** 2
    if z_term > 1.0:
        return np.zeros((nx, ny), dtype=np.float32)
    x_values = np.linspace(-1.0, 1.0, nx, dtype=np.float32)
    y_values = np.linspace(-1.0, 1.0, ny, dtype=np.float32)
    x_term = ((x_values[:, None] - center_x) / radius_x) ** 2
    y_term = ((y_values[None, :] - center_y) / radius_y) ** 2
    return ((x_term + y_term + z_term) <= 1.0).astype(np.float32)


class Generator:
    """Generate moving CT phantoms and FBP reconstructions."""

    def __init__(self, parameters: Optional[Dict[str, Any]] = None) -> None:
        self.parameters = get_default_parameters()
        if parameters:
            self.parameters.update(parameters)

    def _reference_phase(self) -> int:
        count = int(self.parameters["nt"])
        mode = str(self.parameters["gt_reference_phase"]).lower()
        if mode == "first":
            return 0
        if mode == "last":
            return max(0, count - 1)
        return max(0, count // 2)

    def _motion(
        self,
        time_fraction: float,
        base_radii: Sequence[float],
        move_amplitude: float,
        scale_amplitude: float,
    ) -> Tuple[Tuple[float, float, float], float]:
        effective_move = move_amplitude
        if min(base_radii) < float(
            self.parameters["minimum_radius_for_motion"]
        ):
            effective_move = 0.0
        center_value = (-1.0 + 2.0 * time_fraction) * effective_move
        return (
            (center_value, center_value, center_value),
            1.0 + scale_amplitude * time_fraction,
        )

    def _sample_parameters(
        self,
        policy: Dict[str, Any],
    ) -> Dict[str, Any]:
        minimum = float(self.parameters["base_radii_min"])
        maximum = float(self.parameters["base_radii_max"])
        difficulty = float(np.clip(policy.get("difficulty", 0.35), 0.0, 1.0))
        focus = bool(policy) and random.random() < float(
            self.parameters["focused_generation_probability"]
        )
        std_fraction = float(
            self.parameters["focused_parameter_std_fraction"]
        )

        def focused_value(
            key: str,
            low: float,
            high: float,
            default: float,
        ) -> float:
            deviation = max(1e-8, (high - low) * std_fraction)
            return float(
                np.clip(
                    np.random.normal(float(policy.get(key, default)), deviation),
                    low,
                    high,
                )
            )

        if focus:
            radius_center = focused_value(
                "radius_mean",
                minimum,
                maximum,
                0.20,
            )
            move = focused_value(
                "move_amp_mean",
                0.0,
                float(self.parameters["move_amp_max"]),
                float(self.parameters["move_amp_max"]) / 2.0,
            )
            scale = focused_value(
                "scale_amp_mean",
                0.0,
                float(self.parameters["scale_amp_max"]),
                float(self.parameters["scale_amp_max"]) / 2.0,
            )
            mode = "focused"
        else:
            radius_center = minimum + np.clip(
                np.random.exponential(
                    float(self.parameters["radius_exponential_scale"])
                ),
                0.0,
                maximum - minimum,
            )
            active_move_max = float(self.parameters["move_amp_max"]) * (
                0.20 + 0.80 * difficulty
            )
            active_scale_max = float(self.parameters["scale_amp_max"]) * (
                0.20 + 0.80 * difficulty
            )
            move = np.clip(
                np.random.exponential(
                    float(self.parameters["move_exponential_scale"])
                ),
                0.0,
                active_move_max,
            )
            scale = np.clip(
                np.random.exponential(
                    float(self.parameters["scale_exponential_scale"])
                ),
                0.0,
                active_scale_max,
            )
            mode = "exploration"
        spread = min(
            float(self.parameters["base_radii_spread"]),
            radius_center - 1e-4,
        )
        spread = max(0.0, spread)
        radii = radius_center + np.random.uniform(-spread, spread, size=3)
        vibration_limit = float(
            self.parameters.get("vibration_max_pixels", 3.0)
        )
        vibration_limit = float(np.clip(vibration_limit, 0.0, 3.0))
        if bool(self.parameters.get("vibration_enabled", True)):
            focused_vibration = float(
                policy.get("vibration_pixels_mean", vibration_limit / 2.0)
            )
            if focus:
                vibration_scale = focused_value(
                    "vibration_pixels_mean",
                    0.0,
                    vibration_limit,
                    focused_vibration,
                )
            else:
                vibration_scale = vibration_limit * (0.15 + 0.85 * difficulty)
            vibration_pixels = np.random.uniform(
                0.0,
                max(0.0, vibration_scale),
                size=3,
            ).astype(np.float64)
        else:
            vibration_pixels = np.zeros(3, dtype=np.float64)
        frequency_min = max(0.01, float(
            self.parameters.get("vibration_frequency_min", 1.0)
        ))
        frequency_max = max(
            frequency_min,
            float(self.parameters.get("vibration_frequency_max", 6.0)),
        )
        vibration_frequency = np.random.uniform(
            frequency_min,
            frequency_max,
            size=3,
        ).astype(np.float64)
        vibration_phase = np.random.uniform(
            0.0,
            2.0 * np.pi,
            size=3,
        ).astype(np.float64)
        return {
            "base_radii": np.clip(radii, minimum, maximum),
            "move_amp": float(move),
            "scale_amp": float(scale),
            "vibration_pixels": vibration_pixels,
            "vibration_frequency": vibration_frequency,
            "vibration_phase": vibration_phase,
            "generation_mode": mode,
            "difficulty": difficulty,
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
        """Generate one moving CT volume, saved as 2-D training slices."""
        parameters = self._sample_parameters(policy)
        nx = int(self.parameters["nx"])
        ny = int(self.parameters["ny"])
        nt = int(self.parameters["nt"])
        angle_count = int(self.parameters["n_angles"])
        detector_count = int(self.parameters["detector_count"])
        radii = parameters["base_radii"]
        nz = max(8, int(round(nx * float(radii[2]))))
        log(
            "Motion generator: "
            f"mode={parameters['generation_mode']}, "
            f"radii={np.round(radii, 4).tolist()}, "
            f"move={parameters['move_amp']:.4f}, "
            f"scale={parameters['scale_amp']:.4f}, "
            f"vibration_px={np.round(parameters['vibration_pixels'], 3).tolist()}, "
            f"difficulty={parameters['difficulty']:.2f}, nz={nz}."
        )
        angles = np.deg2rad(
            np.linspace(0.0, 180.0, angle_count, endpoint=False)
        )
        phases = np.floor(
            np.arange(angle_count, dtype=np.float64) * nt / angle_count
        ).astype(np.int64)
        phase_indices = [
            np.flatnonzero(phases == phase_index)
            for phase_index in range(nt)
        ]
        z_coordinates = np.linspace(-1.0, 1.0, nz)
        reference_phase = self._reference_phase()
        warmup = _ellipsoid_slice(
            nx,
            ny,
            float(z_coordinates[nz // 2]),
            radii,
            (0.0, 0.0, 0.0),
        )
        _ = _radon(warmup, angles[:2], detector_count)
        saved = 0
        for slice_index, z_coordinate in enumerate(z_coordinates):
            if stop_event.is_set():
                break
            sinogram = np.zeros((detector_count, angle_count), np.float64)
            reference_mask = np.zeros((nx, ny), np.float32)
            for phase_index, indices in enumerate(phase_indices):
                if stop_event.is_set():
                    break
                fraction = phase_index / max(1, nt - 1)
                center, phase_scale = self._motion(
                    fraction,
                    radii,
                    parameters["move_amp"],
                    parameters["scale_amp"],
                )
                pixel_steps = np.asarray(
                    [
                        2.0 / max(1, nx - 1),
                        2.0 / max(1, ny - 1),
                        2.0 / max(1, nz - 1),
                    ],
                    dtype=np.float64,
                )
                vibration = (
                    parameters["vibration_pixels"]
                    * pixel_steps
                    * np.sin(
                        2.0
                        * np.pi
                        * parameters["vibration_frequency"]
                        * fraction
                        + parameters["vibration_phase"]
                    )
                )
                center = tuple(
                    float(value + offset)
                    for value, offset in zip(center, vibration)
                )
                phase_radii = tuple(value * phase_scale for value in radii)
                phantom = _ellipsoid_slice(
                    nx,
                    ny,
                    float(z_coordinate),
                    phase_radii,
                    center,
                )
                if phase_index == reference_phase:
                    reference_mask = phantom
                if indices.size and np.any(phantom):
                    sinogram[:, indices] = _radon(
                        phantom,
                        angles[indices],
                        detector_count,
                    )
            if stop_event.is_set():
                break
            if bool(self.parameters["poisson_noise"]):
                sinogram = _poisson(
                    sinogram,
                    float(self.parameters["i0"]),
                )
            reconstruction = _fbp(
                sinogram,
                angles,
                nx,
                str(self.parameters["fbp_filter"]),
                bool(self.parameters["fbp_normalization"]),
            )
            mask_bool = binary_fill_holes(reference_mask.astype(bool))
            if np.count_nonzero(mask_bool) < int(
                self.parameters["minimum_slice_pixels"]
            ):
                continue
            finite = reconstruction[np.isfinite(reconstruction)]
            if finite.size == 0:
                continue
            minimum = float(np.min(finite))
            maximum = float(np.max(finite))
            if maximum <= minimum:
                continue
            image = np.clip(
                (reconstruction - minimum) / (maximum - minimum),
                0.0,
                1.0,
            )
            gt = mask_bool.astype(np.float32) * float(
                self.parameters["gt_inner_fraction"]
            )
            dtype_name = str(self.parameters["output_dtype"]).lower()
            if dtype_name not in {"uint8", "uint16", "float32"}:
                dtype_name = "uint8"
            identifier = (
                f"{self.parameters['prefix']}sample_{sample_index:05d}"
                f"_z{slice_index:03d}_t{reference_phase:03d}"
            )
            image_output = _to_dtype(image, dtype_name)
            _write_tiff(
                os.path.join(paths["gt"], f"{identifier}_GT.tif"),
                _to_dtype(gt, dtype_name),
            )
            _write_tiff(
                os.path.join(paths["mask"], f"{identifier}_MASK.tif"),
                mask_bool.astype(np.uint8) * 255,
            )
            metadata = {
                "time": datetime.now().isoformat(timespec="seconds"),
                "task": "motion_artifact",
                "generator_backend": PLUGIN_INFO["name"],
                "cycle": cycle,
                "sample_idx": sample_index,
                "slice_idx": slice_index,
                "reference_phase": reference_phase,
                "nx": nx,
                "ny": ny,
                "nz": nz,
                "nt": nt,
                "n_angles": angle_count,
                "detector_count": detector_count,
                "i0": float(self.parameters["i0"]),
                "base_radii": [float(value) for value in radii],
                "move_amp": parameters["move_amp"],
                "scale_amp": parameters["scale_amp"],
                "vibration_pixels": [
                    float(value)
                    for value in parameters["vibration_pixels"]
                ],
                "vibration_frequency": [
                    float(value)
                    for value in parameters["vibration_frequency"]
                ],
                "vibration_phase": [
                    float(value)
                    for value in parameters["vibration_phase"]
                ],
                "vibration_max_pixels": float(
                    self.parameters.get("vibration_max_pixels", 3.0)
                ),
                "generation_mode": parameters["generation_mode"],
                "difficulty": float(parameters["difficulty"]),
                "filter_used": str(self.parameters["fbp_filter"]),
                "synthetic_dtype": dtype_name,
                "normalization_min": minimum,
                "normalization_max": maximum,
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
            if slice_index % max(1, nz // 10) == 0:
                log(f"Motion reconstruction: {slice_index + 1}/{nz} slices.")
        gc.collect()
        return saved
