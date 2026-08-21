"""Environment and hardware inspection for the AIR Suite launcher."""

from __future__ import annotations

import sys
from dataclasses import dataclass
from importlib import metadata
from typing import Any, Dict, List, Optional, Sequence, Tuple

from air_core.system_metrics import (
    available_gpu_details,
    host_hardware_details,
    nvidia_cuda_compatibility_version,
)


STATUS_OK = "ok"
STATUS_WARNING = "warning"
STATUS_MISSING = "missing"

REFERENCE_PYTHON = "3.9"
REFERENCE_CUDA = "11.8"
REFERENCE_PACKAGES: Sequence[Tuple[str, str, str]] = (
    ("NumPy", "numpy", "1.24.3"),
    ("Pillow", "Pillow", "11.3.0"),
    ("SciPy", "scipy", "1.13.1"),
    ("Matplotlib", "matplotlib", "3.9.0"),
    ("tifffile", "tifffile", "2023.8.12"),
    ("psutil", "psutil", "7.0.0"),
    ("Numba", "numba", "0.60.0"),
    ("PyTorch", "torch", "2.7.1+cu118"),
    ("torchvision", "torchvision", "0.22.1+cu118"),
)


@dataclass(frozen=True)
class EnvironmentStatus:
    """One version check shown in the launcher."""

    component: str
    required: str
    detected: str
    status: str
    note: str = ""


@dataclass(frozen=True)
class SystemSnapshot:
    """Host and NVIDIA hardware information shown in the launcher."""

    cpu_physical_cores: Optional[int]
    cpu_logical_cores: Optional[int]
    memory_total_bytes: Optional[int]
    memory_available_bytes: Optional[int]
    memory_free_bytes: Optional[int]
    gpus: Tuple[Dict[str, Any], ...]
    cuda_driver_capability: str


def _version_tuple(value: str) -> Tuple[int, ...]:
    result: List[int] = []
    for part in value.split("."):
        digits = "".join(character for character in part if character.isdigit())
        if not digits:
            break
        result.append(int(digits))
    return tuple(result)


def _package_status(
    display_name: str,
    distribution_name: str,
    required: str,
) -> EnvironmentStatus:
    try:
        detected = metadata.version(distribution_name)
    except metadata.PackageNotFoundError:
        return EnvironmentStatus(
            component=display_name,
            required=required,
            detected="not installed",
            status=STATUS_MISSING,
            note="Package is missing from the active Python environment.",
        )
    status = STATUS_OK if detected == required else STATUS_WARNING
    note = "" if status == STATUS_OK else "Installed version differs."
    return EnvironmentStatus(
        component=display_name,
        required=required,
        detected=detected,
        status=status,
        note=note,
    )


def inspect_environment() -> List[EnvironmentStatus]:
    """Inspect Python, pinned packages and NVIDIA CUDA-driver capability."""
    python_detected = f"{sys.version_info.major}.{sys.version_info.minor}"
    python_ok = python_detected == REFERENCE_PYTHON
    values = [
        EnvironmentStatus(
            component="Python",
            required=REFERENCE_PYTHON,
            detected=(
                f"{sys.version_info.major}.{sys.version_info.minor}."
                f"{sys.version_info.micro}"
            ),
            status=STATUS_OK if python_ok else STATUS_WARNING,
            note="" if python_ok else "AIR Suite targets the Python 3.9 series.",
        )
    ]
    for display_name, distribution_name, required in REFERENCE_PACKAGES:
        values.append(
            _package_status(display_name, distribution_name, required)
        )

    gpu_details = available_gpu_details()
    cuda_version = nvidia_cuda_compatibility_version()
    if not gpu_details:
        values.append(
            EnvironmentStatus(
                component="NVIDIA CUDA driver",
                required=f">= {REFERENCE_CUDA}",
                detected="not detected",
                status=STATUS_MISSING,
                note=(
                    "nvidia-smi or an NVIDIA GPU was not detected. "
                    "CPU operation remains available."
                ),
            )
        )
    else:
        drivers = sorted(
            {
                str(item.get("driver_version", ""))
                for item in gpu_details
                if item.get("driver_version")
            }
        )
        driver_note = ", ".join(drivers) if drivers else "unknown"
        if not cuda_version:
            values.append(
                EnvironmentStatus(
                    component="NVIDIA CUDA driver",
                    required=f">= {REFERENCE_CUDA}",
                    detected=f"driver {driver_note}; CUDA capability unknown",
                    status=STATUS_WARNING,
                    note="nvidia-smi did not report a CUDA capability version.",
                )
            )
        else:
            compatible = _version_tuple(cuda_version) >= _version_tuple(
                REFERENCE_CUDA
            )
            values.append(
                EnvironmentStatus(
                    component="NVIDIA CUDA driver",
                    required=f">= {REFERENCE_CUDA}",
                    detected=f"CUDA {cuda_version} · driver {driver_note}",
                    status=STATUS_OK if compatible else STATUS_WARNING,
                    note=(
                        "Driver reports compatible CUDA capability."
                        if compatible
                        else (
                            "Driver CUDA capability is below the AIR "
                            "reference."
                        )
                    ),
                )
            )
    return values


def collect_system_snapshot() -> SystemSnapshot:
    """Collect CPU, RAM and NVIDIA GPU information without importing torch."""
    host = host_hardware_details()
    return SystemSnapshot(
        cpu_physical_cores=host.get("cpu_physical_cores"),
        cpu_logical_cores=host.get("cpu_logical_cores"),
        memory_total_bytes=host.get("memory_total_bytes"),
        memory_available_bytes=host.get("memory_available_bytes"),
        memory_free_bytes=host.get("memory_free_bytes"),
        gpus=tuple(available_gpu_details()),
        cuda_driver_capability=nvidia_cuda_compatibility_version(),
    )


def _gib(value: Optional[int]) -> str:
    if value is None:
        return "not available"
    return f"{value / (1024 ** 3):.2f} GiB"


def format_system_snapshot(snapshot: SystemSnapshot) -> str:
    """Format a readable multi-line hardware summary for the launcher."""
    physical = (
        str(snapshot.cpu_physical_cores)
        if snapshot.cpu_physical_cores is not None
        else "not available"
    )
    logical = (
        str(snapshot.cpu_logical_cores)
        if snapshot.cpu_logical_cores is not None
        else "not available"
    )
    lines = [
        "CPU",
        f"  Physical cores : {physical}",
        f"  Logical cores  : {logical}",
        "",
        "System memory",
        f"  Total          : {_gib(snapshot.memory_total_bytes)}",
        f"  Available      : {_gib(snapshot.memory_available_bytes)}",
        f"  Free           : {_gib(snapshot.memory_free_bytes)}",
        "",
        "NVIDIA GPUs",
    ]
    if not snapshot.gpus:
        lines.append("  No NVIDIA GPU detected by nvidia-smi.")
    else:
        for gpu in snapshot.gpus:
            lines.extend(
                [
                    f"  GPU {gpu['index']}: {gpu['name']}",
                    (
                        "    VRAM total/free: "
                        f"{float(gpu['memory_total_gib']):.2f} / "
                        f"{float(gpu['memory_free_gib']):.2f} GiB"
                    ),
                    f"    Driver         : {gpu['driver_version']}",
                ]
            )
    if snapshot.cuda_driver_capability:
        lines.extend(
            [
                "",
                (
                    "NVIDIA driver CUDA capability: "
                    f"{snapshot.cuda_driver_capability}"
                ),
            ]
        )
    return "\n".join(lines)
