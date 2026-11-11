"""Validate AIR Suite HTML documentation and required topics."""

from __future__ import annotations

import re
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS = PROJECT_ROOT / "docs"


def main() -> int:
    required = {
        "index.html",
        "requirements.html", "launcher.html",
        "trainer_overview.html",
        "inference_overview.html",
        "model_selection.html",
        "inference_operation.html",
        "inference_api.html",
        "inference_outputs.html",
        "inference_parameters.html",
        "cuda_headless.html",
        "shared_core.html",
        "networks.html",
        "generators.html",
        "losses.html",
        "extending.html",
        "troubleshooting.html",
        "changelog.html",
    }
    assert required.issubset({path.name for path in DOCS.glob("*.html")})
    unresolved = []
    for page in DOCS.glob("*.html"):
        text = page.read_text(encoding="utf-8")
        assert "Release validation" not in text
        for href in re.findall(r'href="([^"]+)"', text):
            if href.startswith(("http://", "https://", "mailto:", "#")):
                continue
            target = (page.parent / href.split("#", 1)[0]).resolve()
            if href and not target.exists():
                unresolved.append((page.name, href))
    assert not unresolved, unresolved
    index = (DOCS / "index.html").read_text(encoding="utf-8")
<<<<<<< HEAD
    assert "AIR Trainer v1.3.1" in index
=======
    assert "AIR Trainer v2.0.1" in index
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
    assert "AIR Inference Studio" in index
    requirements = (DOCS / "requirements.html").read_text(encoding="utf-8")
    for token in (
        "Python 3.9",
        "NumPy",
        "PyTorch",
        "CUDA",
    ):
        assert token in requirements
    cuda_help = (DOCS / "cuda_headless.html").read_text(encoding="utf-8")
    for option in (
        "--headless",
        "--list-plugins",
        "--task",
        "--data-mode",
        "--work-root",
        "--dataset-root",
        "--real-data-root",
        "--parameter-file",
        "--generator",
        "--loss",
        "--networks",
        "--gpus",
        "--rounds",
        "--preview",
        "--plugin-root",
        "--config",
        "--input",
        "--output",
        "--model-root",
        "--checkpoint",
        "--selection-profile",
        "--list-models",
        "--tile-size",
        "--overlap",
        "--batch-per-gpu",
        "--no-auto-batch",
        "--non-recursive",
        "--no-confidence",
        "--no-previews",
    ):
        assert option in cuda_help, option
    launcher = (DOCS / "launcher.html").read_text(encoding="utf-8")
    launcher_lower = launcher.lower()
    for token in (
        "green",
        "yellow",
        "red",
        "physical and logical cpu-core counts",
        "available",
        "vram",
        "preferences",
    ):
        assert token in launcher_lower, token

    inference = (DOCS / "inference_overview.html").read_text(
        encoding="utf-8"
    )
    inference_lower = inference.lower()
    for token in (
        "recursive",
        "validation loss",
        "original images are never overwritten",
        "csv",
    ):
        assert token in inference_lower
    print("AIR Suite documentation test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
