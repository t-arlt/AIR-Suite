"""Run compact or full AIR Suite portable regression tests."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]

COMPACT_TESTS: Sequence[str] = (
    "launcher_environment_test.py",
    "launcher_gui_smoke_test.py",
    "plugin_contract_test.py",
    "batch_probe_isolation_test.py",
    "adaptive_strategy_test.py",
    "shared_core_test.py",
<<<<<<< HEAD
=======
    "v2_training_controls_test.py",
    "v201_batch_theme_test.py",
    "v201_docs_test.py",
    "v201_gui_controls_test.py",
    "v2_streaming_test.py",
    "v2_documentation_test.py",
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    "training_performance_v130_test.py",
    "smoke_test.py",
    "documentation_test.py",
    "english_interface_test.py",
    "v06_ring_feature_test.py",
    "suite_documentation_test.py",
    "python_api_import_test.py",
    "inference_integration_test.py",
    "inference_gui_smoke_test.py",
    "inference_gui_workflow_test.py",
)
FULL_TESTS: Sequence[str] = (
    "multi_loss_training_test.py",
    "v06_feature_test.py",
    "cpu_integration_suite.py",
)


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run portable AIR Suite regression tests."
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help=(
            "Also run the slower CT-motion feature test and all three CPU "
            "end-to-end data-mode integrations."
        ),
    )
    return parser.parse_args()


def _environment() -> dict[str, str]:
    """Return a consistent CPU test environment."""
    environment = os.environ.copy()
    environment.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    environment.setdefault("OMP_NUM_THREADS", "1")
    environment.setdefault("MKL_NUM_THREADS", "1")
    environment.setdefault("OPENBLAS_NUM_THREADS", "1")
    environment.setdefault("MPLBACKEND", "Agg")
    return environment


def _run_test(filename: str, environment: dict[str, str]) -> None:
    """Run one test in a clean Python interpreter."""
    print(f"\n=== {filename} ===", flush=True)
    subprocess.run(
        [sys.executable, "-u", str(PROJECT_ROOT / "tests" / filename)],
        check=True,
        cwd=PROJECT_ROOT,
        env=environment,
    )


def main() -> int:
    """Compile the project and execute the requested test level."""
    args = _arguments()
    environment = _environment()
    subprocess.run(
        [sys.executable, "-m", "compileall", "-q", str(PROJECT_ROOT)],
        check=True,
        cwd=PROJECT_ROOT,
        env=environment,
    )
    tests = list(COMPACT_TESTS)
    if args.full:
        tests.extend(FULL_TESTS)
    for filename in tests:
        _run_test(filename, environment)
    print("\nAll requested AIR Suite portable tests passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
