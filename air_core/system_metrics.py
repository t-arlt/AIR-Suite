"""System monitoring without opening a CUDA context in the GUI process."""

from __future__ import annotations

import os
import subprocess
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    import psutil
except Exception:
    psutil = None


def _run_nvidia_smi(arguments: Sequence[str], timeout: float = 3.0) -> str:
    command = ["nvidia-smi", *arguments]
    options: Dict[str, Any] = {
        "capture_output": True,
        "text": True,
        "timeout": timeout,
        "check": False,
    }
    if os.name == "nt" and hasattr(subprocess, "CREATE_NO_WINDOW"):
        options["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        result = subprocess.run(command, **options)
    except (OSError, subprocess.SubprocessError):
        return ""
    return result.stdout if result.returncode == 0 else ""


def available_gpu_descriptions() -> List[Tuple[int, str]]:
    """Return physical GPU IDs and names via ``nvidia-smi``."""
    output = _run_nvidia_smi(
        ["--query-gpu=index,name", "--format=csv,noheader,nounits"]
    )
    descriptions: List[Tuple[int, str]] = []
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",", maxsplit=1)]
        if len(parts) != 2:
            continue
        try:
            descriptions.append((int(parts[0]), parts[1]))
        except ValueError:
            continue
    return descriptions


def query_nvidia_metrics(
    selected_gpu_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Return GPU and VRAM percentages; None includes all physical GPUs."""
    output = _run_nvidia_smi(
        [
            "--query-gpu=index,utilization.gpu,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        timeout=2.0,
    )
    selected = (
        None if selected_gpu_ids is None
        else {int(value) for value in selected_gpu_ids}
    )
    if selected is not None and not selected:
        return {"gpu": {}, "vram": {}}
    gpu_values: Dict[str, float] = {}
    vram_values: Dict[str, float] = {}
    for line in output.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) != 4:
            continue
        try:
            index = int(parts[0])
            utilization = float(parts[1])
            used = float(parts[2])
            total = float(parts[3])
        except ValueError:
            continue
        if selected is not None and index not in selected:
            continue
        gpu_values[str(index)] = utilization
        if total > 0.0:
            vram_values[str(index)] = 100.0 * used / total
    return {"gpu": gpu_values, "vram": vram_values}


def collect_system_metrics(
    selected_gpu_ids: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Collect all GPU data by default; filter only when explicitly asked."""
    values = query_nvidia_metrics(selected_gpu_ids)
    values["cpu"] = None
    values["ram"] = None
    if psutil is not None:
        try:
            values["cpu"] = float(psutil.cpu_percent(interval=None))
            values["ram"] = float(psutil.virtual_memory().percent)
        except Exception:
            pass
    return values


def gpu_memory_details(
    selected_gpu_ids: Sequence[int],
) -> Dict[int, Dict[str, Any]]:
    """Return names and total VRAM of selected physical GPUs."""
    if not selected_gpu_ids:
        return {}
    output = _run_nvidia_smi(
        [
            "--query-gpu=index,name,memory.total",
            "--format=csv,noheader,nounits",
        ]
    )
    selected = set(int(value) for value in selected_gpu_ids)
    result: Dict[int, Dict[str, Any]] = {}
    for line in output.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 3:
            continue
        try:
            index = int(fields[0])
            memory_mib = float(fields[2])
        except ValueError:
            continue
        if selected and index not in selected:
            continue
        result[index] = {
            "name": fields[1],
            "memory_mib": memory_mib,
            "memory_gb": memory_mib / 1024.0,
        }
    return result


def gpu_memory_signature(selected_gpu_ids: Sequence[int]) -> str:
    """Return a stable cache signature for the selected physical GPUs."""
    details = gpu_memory_details(selected_gpu_ids)
    if not details:
        return "cpu"
    parts = [
        f"{index}:{details[index]['name']}:{details[index]['memory_mib']}"
        for index in sorted(details)
    ]
    return "|".join(parts)


def available_gpu_details() -> List[Dict[str, Any]]:
    """Return physical GPU names, VRAM and driver data via ``nvidia-smi``."""
    output = _run_nvidia_smi(
        [
            "--query-gpu=index,name,memory.total,memory.free,driver_version",
            "--format=csv,noheader,nounits",
        ]
    )
    result: List[Dict[str, Any]] = []
    for line in output.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 5:
            continue
        try:
            index = int(fields[0])
            total_mib = float(fields[2])
            free_mib = float(fields[3])
        except ValueError:
            continue
        result.append(
            {
                "index": index,
                "name": fields[1],
                "memory_total_mib": total_mib,
                "memory_free_mib": free_mib,
                "memory_total_gib": total_mib / 1024.0,
                "memory_free_gib": free_mib / 1024.0,
                "driver_version": fields[4],
            }
        )
    return result


def nvidia_cuda_compatibility_version() -> str:
    """Return the CUDA version supported by the NVIDIA driver, if reported."""
    import re

    output = _run_nvidia_smi([], timeout=3.0)
    match = re.search(r"CUDA Version:\s*([0-9]+(?:\.[0-9]+)?)", output)
    return match.group(1) if match else ""


def host_hardware_details() -> Dict[str, Any]:
    """Return CPU-core and host-memory details without importing PyTorch."""
    logical = os.cpu_count()
    details: Dict[str, Any] = {
        "cpu_physical_cores": None,
        "cpu_logical_cores": logical,
        "memory_total_bytes": None,
        "memory_available_bytes": None,
        "memory_free_bytes": None,
    }
    if psutil is None:
        return details
    try:
        details["cpu_physical_cores"] = psutil.cpu_count(logical=False)
        details["cpu_logical_cores"] = psutil.cpu_count(logical=True)
        memory = psutil.virtual_memory()
        details["memory_total_bytes"] = int(memory.total)
        details["memory_available_bytes"] = int(memory.available)
        details["memory_free_bytes"] = int(memory.free)
    except Exception:
        pass
    return details
