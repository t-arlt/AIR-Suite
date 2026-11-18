"""Verify v2 user guide, param coverage, internal links and local index."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import json
import re
from pathlib import Path
from urllib.parse import urlparse, unquote

from air_trainer.config.manager import iter_leaf_values

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def main() -> None:
    config = json.loads((ROOT / "config/trainer_parameters.json").read_text())
    # Internal controller snapshot keys are intentionally not user settings.
    paths = {
        ".".join(path) for path, _value in iter_leaf_values(config)
        if path and not path[0].startswith("_")
    }
    index = (DOCS / "parameter_index.js").read_text(encoding="utf-8")
    entries = json.loads(index.split("=", 1)[1].strip().rstrip(";"))
    assert {entry["path"] for entry in entries} == paths
    required = (
        "index", "training_modes", "network_selection", "loss_selection",
        "fair_benchmark", "resume", "inference", "denoising", "motion",
        "ring",
    )
    for name in required:
        page = DOCS / "how_to" / (name + ".html")
        assert page.is_file()
        assert 'lang="en"' in page.read_text(encoding="utf-8")
    for page in DOCS.rglob("*.html"):
        source = page.read_text(encoding="utf-8")
        for target in re.findall(r'(?:href|src)="([^"]+)"', source):
            uri = urlparse(target)
            if uri.scheme or target.startswith(("#", "mailto:")):
                continue
            path = page.parent / unquote(uri.path)
            if path.suffix.lower() in {".png", ".jpg", ".jpeg", ".svg"}:
                continue  # Artwork is optional but links must be preserved.
            assert path.exists(), (page, target)
    for entry in entries:
        target = (DOCS / entry["href"].split("#", 1)[0])
        assert target.exists(), entry
    assert 'data-table-filter' in (
        DOCS / "parameters_core.html"
    ).read_text(encoding="utf-8")
    print(f"AIR Suite v2 documentation test passed: {len(entries)} parameters.")


if __name__ == "__main__":
    main()
