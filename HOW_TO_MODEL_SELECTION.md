# AIR Suite v2.0 — Practical Workflow

The complete offline searchable documentation is in [`docs/index.html`](docs/index.html)
and the new [Practical Guide](docs/how_to/index.html).

## Select and test models

1. Inspect source artifacts and required scientific features.
2. Choose a task and representative paired TIFF dataset.
3. For architecture effects, fix a loss and compare CNNs. For loss effects,
   fix a CNN and compare losses.
4. Use **Autonomous training** for exploration; disable it for controlled
   manual experiments.
5. In Manual mode, the three main-window controls are **learning rate**, 
   **weight decay**, and **batch per GPU**. Changes take effect only at the
   next safe epoch boundary, not while a GPU kernel runs.
6. Compare with equal processed samples and independent validation datasets.
7. Use the same task and output root to resume from the latest checkpoint.
8. Preview a representative experimental slice before applying AIR Inference
   to a large TIFF folder.

## Resume

Each candidate has `latest_checkpoint.pt` and `best_model.pt`. Use the same
Task, Work Root, and compatible CNN/loss plug-ins. Controlled stop keeps the last
completed checkpoint; a partial epoch is discarded rather than marked complete.
Generator and DataLoader scheduling are not guaranteed bitwise deterministic.

## Parameter search

The HTML sidebars contain a cross-page offline search of current parameter
paths, defaults and descriptions. Each reference table retains its local filter.

## Hardware

The Trainer retains isolated CUDA processes and `DataParallel`. CUDA
utilization and Windows spawn behavior must be tested on the deployment system.
