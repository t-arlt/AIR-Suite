"""Model-state helpers shared by AIR Trainer and AIR Inference."""

from __future__ import annotations

from typing import Any, Dict


def strip_module_prefix(
    state_dict: Dict[str, Any],
) -> Dict[str, Any]:
    """Remove a DataParallel ``module.`` prefix from state keys."""
    return {
        key[7:] if key.startswith("module.") else key: value
        for key, value in state_dict.items()
    }
