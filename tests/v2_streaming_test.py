"""Bounded-memory inference-file discovery and CSV summary regression."""

from __future__ import annotations

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import csv
import tempfile
from pathlib import Path

from air_inference.files import count_tiffs, iter_tiffs
from air_inference.processing.preview import save_summary_graphs


def main() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary) / "inputs"
        root.mkdir()
        (root / "a").mkdir()
        (root / "AIR_results").mkdir()
        (root / "a" / "01.tif").write_bytes(b"fake TIFF")
        (root / "a" / "02.TIFF").write_bytes(b"fake TIFF")
        (root / "a" / "02_GT.tif").write_bytes(b"exclude")
        (root / "AIR_results" / "output.tif").write_bytes(b"exclude")
        assert count_tiffs(str(root)) == 2
        assert len(list(iter_tiffs(str(root)))) == 2
        assert count_tiffs(str(root), recursive=False) == 0
        csv_path = Path(temporary) / "data.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "status", "processing_seconds", "confidence_mean",
                "correction_mae_normalized", "edge_retention_ratio"
            ])
            writer.writeheader()
            for index in range(12000):
                writer.writerow({
                    "status": "processed",
                    "processing_seconds": 0.01 + index % 5 * 0.002,
                    "confidence_mean": 0.8,
                    "correction_mae_normalized": 0.05,
                    "edge_retention_ratio": 0.98,
                })
        output = Path(temporary) / "summary.png"
        save_summary_graphs(str(csv_path), str(output))
        assert output.is_file() and output.stat().st_size > 1000
    print("AIR Suite v2 streaming test passed.")


if __name__ == "__main__":
    main()
