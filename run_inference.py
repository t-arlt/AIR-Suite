# -*- coding: utf-8 -*-
"""Launch AIR Inference Studio & Batch Processor."""

from __future__ import annotations

import multiprocessing as mp

from air_inference.cli import main


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
