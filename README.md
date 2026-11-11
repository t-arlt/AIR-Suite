<<<<<<< HEAD
# AIR Suite v1.3.1
=======
# AIR Suite v2.0.1
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)

<small>Autonomous Image Restoration</small>

**Author:** Tobias Arlt  
**Institution:** Helmholtz-Zentrum Berlin

AIR Suite combines model development and production inference for
restoration of grayscale TIFF tomography data:

<<<<<<< HEAD
- **AIR Trainer v1.3.1** trains and compares restoration CNNs using paired
  data, synthetic generators, selectable loss functions, adaptive training,
  checkpoint provenance, CUDA and multi-GPU execution.
- **AIR Inference Studio & Batch Processor v1.3.1** ranks compatible Trainer
=======
- **AIR Trainer v2.0.1** trains and compares restoration CNNs using paired
  data, synthetic generators, selectable loss functions, adaptive training,
  checkpoint provenance, CUDA and multi-GPU execution.
- **AIR Inference Studio & Batch Processor v2.0.1** ranks compatible Trainer
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
  checkpoints, previews one selected model, and applies it recursively to
  complete TIFF folder trees.
- **AIR Core** supplies the task contracts, plug-in registry, TIFF handling,
  normalization, checkpoint provenance, model-selection profiles, shared
  GUI primitives and run manifests used by both applications.

The shared core prevents the Trainer and Inference applications from silently
using different network definitions, task semantics or preprocessing rules.
New checkpoints store the exact model-input normalization used during
training and a human-readable sidecar manifest.

<<<<<<< HEAD
<img src="suite_icon.png" width="444" alt="ICON">

=======
## Automatic batch sizing (v2.0.1)

The Trainer main panel offers an **Automatic batch sizing** switch
independent of **Autonomous training**. Every CPU/CUDA training start or
resume evaluates its batch safety (isolated CUDA probes for GPU training).
With runtime sizing OFF, the selected batch remains unchanged by automatic
VRAM adaptation across rounds; the live log records calibration and state.
Explicit manual batch changes remain available between epochs, and emergency
CUDA OOM handling can still lower unsafe batches.

The Inference GUI provides its own switch. OFF uses a matching cached tile
batch or the configured fallback without starting new probe processes.

Launcher, Trainer and Inference support **System** (default), **Dark** and
**Bright** appearance modes. See `docs/imprint.html` for licenses, citation,
institutional contact details and a related tomography article DOI.
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)

## AIR Suite launcher

Start the shared launcher with:

```bash
python run_suite.py
```

The launcher starts Trainer or Inference in separate processes and provides a
read-only environment overview before work begins:

- Python and all pinned package versions;
- PyTorch/torchvision CUDA 11.8 wheel versions;
- NVIDIA driver CUDA capability from `nvidia-smi`;
- physical/logical CPU-core counts;
- total, available and free system RAM;
- NVIDIA GPU names, total/free VRAM and driver versions.

Matching reference versions are shown in green, differing versions in yellow
and missing components in red. The launcher does not import PyTorch and does
not create a CUDA context. Preferences control startup checks, hardware refresh
and whether the launcher remains open after starting a component.

<<<<<<< HEAD
=======
## What's new in AIR Suite v2.0.1

- Shared `air_core.training_controls` contract for process-safe GUI and worker
  control snapshots, without importing PyTorch or CUDA into Tkinter.
- A main-screen **Autonomous training** checkbox. When disabled, live manual
  **learning rate**, **weight decay**, and **batch per GPU** controls appear.
  Changes are applied at **epoch boundaries**, not in the middle of a batch.
- Controlled stop preserves the previous **completed** checkpoint rather than
  overwriting it with a partially trained epoch. Resume loads this checkpoint.
- The Python headless Trainer supports `--manual` and `--autonomous`.
- Inference runs use streaming TIFF discovery and immediate CSV append; they
  do not accumulate all processed image rows in the parent process.
- Cross-page offline parameter search in the English HTML documentation;
  original tabular parameter filters and explanations are retained.
- Reduced progress-bar height, retaining the existing animated design.

**Compatibility:** The five `net_*.py` architectures and the ten existing loss
plug-ins are retained. The original plugin paths remain available. Note that
strict interruption and live-control behavior should be validated on the
Windows/CUDA target systems before publishing a production release.

>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
## Main capabilities

### AIR Trainer

- Denoising, motion-artifact correction and ring-artifact correction.
- Existing data, generated data, or a combination of both.
- `gen_*.py`, `net_*.py` and `loss_*.py` plug-ins.
- Multi-select CNN and loss benchmarking, using one independent candidate
  for every selected CNN/loss combination.
- Equal processed-sample budgets for fairer cross-model comparisons.
- Conservative VRAM-guided batch control with repeated-measurement hysteresis;
  batch size is treated as a hardware parameter, not a scientific
  hyperparameter.
- Multi-process CPU generators, persistent DataLoader workers and detailed
  per-epoch performance profiling for GPU-pipeline optimization.
- Patch curriculum, hyperparameter adaptation and CNN tournament modes.
- Validation loss, PSNR, SSIM, MAE, edge error, gradient error and mask Dice.
- Restartable checkpoints with task, architecture, data and environment
  provenance.

### AIR Inference Studio & Batch Processor

- Thematic model browser grouped by restoration task.
- Transparent selection profiles for general quality, microstructure
  preservation, conservative restoration and task-specific ranking.
- Architecture-based compatibility checking. A harmless source-file or
  formatting change no longer blocks a checkpoint when its parameter
  structure is unchanged.
- Exact reuse of the model-input normalization used during AIR Trainer training.
- Automatic first-image preview with previous/next navigation, scrollbars,
  panning and mouse-wheel zoom.
- Recursive TIFF processing while preserving relative folder structure,
  shape, stack depth, numeric data type and best-effort spatial resolution.
- Disposable CUDA workers, isolated auto-batch probes, OOM retry and
  `DataParallel` for selected GPUs.
- Extended CSV provenance and a reproducible `run_manifest.json`.
- One implementation shared by GUI, CLI and the external Python API.

## Reference environment

- Python 3.9
- NumPy 1.24.3
- Pillow 11.3.0
- SciPy 1.13.1
- Matplotlib 3.9.0
- tifffile 2023.8.12
- psutil 7.0.0
- Numba 0.60.0
- PyTorch 2.7.1+cu118
- torchvision 0.22.1+cu118

## Installation

Windows:

```bat
scripts\install_windows_py39.bat cu118 air_suite_py39
conda activate air_suite_py39
python -m pip install -e . --no-deps
```

Linux:

```bash
chmod +x scripts/install_linux_py39.sh
./scripts/install_linux_py39.sh cu118 air_suite_py39
conda activate air_suite_py39
python -m pip install -e . --no-deps
```

## Start the applications

```bash
python run_suite.py
python run_trainer.py
python run_inference.py
```

Windows and Linux launcher scripts are included in the repository root.

## Headless inference

Select the best compatible model for a task and profile:

```bash
python run_inference.py --headless \
  --input /data/tomography \
  --model-root /data/air_training_runs \
  --task motion_artifact \
  --selection-profile motion_artifact \
  --gpus 0,1
```

Use a reproducible run configuration:

```bash
python run_inference.py --headless \
  --config config/inference_run.example.json
```

List ranked models without opening CUDA:

```bash
python run_inference.py --list-models \
  --model-root /data/air_training_runs \
  --selection-profile microstructure
```

## Python API

```python
from air_inference import InferenceConfig
from air_inference import InferenceEngine
from air_inference import ModelSelectionConfig


def main() -> None:
    config = InferenceConfig(
        input_root="/data/tomography",
        output_root="/data/tomography_restored",
        gpu_ids=(0, 1),
        model=ModelSelectionConfig(
            model_root="/data/air_training_runs",
            task="ring_artifact",
            profile="ring_artifact",
        ),
    )
    result = InferenceEngine().run(config)
    print(result.output_root)
    print(result.csv_path)
    print(result.run_manifest_path)


if __name__ == "__main__":
    main()
```

The main guard is required for Windows-compatible multiprocessing. The caller,
GUI and CLI do not initialize CUDA; model scanning, probing and inference run
in child processes.

## Checkpoint and inference provenance

Each new Trainer checkpoint contains and writes to a sidecar manifest:

- formal `TaskSpec` and channel semantics;
- network, loss and generator names, versions and hashes;
- architecture signature independent of source formatting;
- exact training and inference normalization policies;
- dataset count and deterministic dataset-manifest hash;
- patch, base-channel and batch settings;
- Python, PyTorch, CUDA and platform information;
- validation metrics and training history.

Each inference run records the selected model, ranking profile, complete
configuration, GPU selection, environment, file counts and final status in
`run_manifest.json`. Per-image details and optional input/output hashes are
written to `inference_log.csv`.

## Documentation

Open [`docs/index.html`](docs/index.html).

Important sections:

- [Suite launcher and diagnostics](docs/launcher.html)
- [Shared core and compatibility](docs/shared_core.html)
- [Model selection and profiles](docs/model_selection.html)
- [Inference GUI and batch processing](docs/inference_operation.html)
- [CLI and Python API](docs/inference_api.html)
- [Inference outputs and provenance](docs/inference_outputs.html)
- [CUDA, multi-GPU and headless operation](docs/cuda_headless.html)
- [Adding plug-ins](docs/extending.html)
<<<<<<< HEAD
=======
- [Changelog](docs/changelog.html)
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)

## Scope and scientific responsibility

AIR Inference applies one selected model per run. It deliberately does not
include model ensembles, automatic video creation or a dry-run estimator.
Restored images must be validated on representative experimental data. A
visually plausible output is not evidence that phase boundaries, small
structures or gray values are physically correct.
<<<<<<< HEAD
=======

## Streaming and result history

In version 2, the production inference controller does not retain a per-image
`rows` list. The `InferenceRunResult.rows` compatibility field is intentionally
empty for folder runs; retrieve per-image records from the append-only
`inference_log.csv`. Single-image previews retain their one-row result.

Original checkpoints and generated datasets are not migrated or modified
by installation. AIR Suite v2 should be tested on a **copy** of active
training output folders before replacing existing workflows.
>>>>>>> d1f95e9 (Update AIR Suite to v2.0.1)
