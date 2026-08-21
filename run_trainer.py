# -*- coding: utf-8 -*-
"""Launch Autonomous Image Restoration Trainer version 06."""

from __future__ import annotations

import multiprocessing as mp
import os
import sys

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def main() -> int:
    """Start the GUI or the headless SSH-compatible console interface."""
    from air_trainer.cli import build_argument_parser, run_headless

    parser = build_argument_parser()
    arguments = parser.parse_args()
    if arguments.headless or arguments.list_plugins:
        os.environ.setdefault("MPLBACKEND", "Agg")
        try:
            return run_headless(arguments)
        except Exception as exc:
            print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1

    from air_trainer.gui.app import launch_gui

    launch_gui()
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
