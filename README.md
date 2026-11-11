# AIR Suite
<small>Autonomous Image Restoration Suite</small>

AIR Suite combines model development and production inference for restoration of grayscale TIFF tomography data:

- **AIR Trainer** trains and compares restoration CNNs using paired data, synthetic generators, selectable loss functions, adaptive training, checkpoint provenance, CUDA and multi-GPU execution. Provides auotomous training and training by manually defined parameters Controlled training stop preserves the previous checkpoints and allows for resume of the process later, also on other machines.
	- Add your own **Data generators** to train on specific image artifacts
	- Add your own **Network** structures for training/inference and compare results of existing networks
	- Test the impact of different **Loss functions** on the training process and result
- **AIR Inference Studio & Batch Processor** ranks compatible Trainer checkpoints, previews one selected model, and applies it recursively to complete TIFF folder trees.
- **AIR Core** The shared core prevents the Trainer and Inference applications from silently using different network definitions, task semantics or preprocessing rules. supplies the task contracts, plug-in registry, TIFF handling, normalization, checkpoint provenance, model-selection profiles, shared GUI primitives and run manifests used by both applications.

<img src="suite_icon.png" width="444" alt="ICON">


## Performance, Stability, and User Experience

AIR Suite is designed for reliable and efficient operation through a modular, **asynchronous architecture** that separates data generation, neural-network training, inference, and **graphical user-interface** operations into independent threads and isolated worker processes. All functions available under **headless operation**. This separation improves responsiveness, resource management, and CUDA stability, particularly during long-running computations and multi-GPU execution. **Automatic batch-size calibration** optimizes memory utilization according to the available hardware, while configurable runtime adaptation allows users to balance computational efficiency and stability. A comprehensive **resume functionality** enables interrupted training and processing tasks to continue from saved checkpoints without restarting the entire workflow. **Autonomous training** supports continuous data generation, adaptive hyperparameter optimization, and systematic model evaluation with minimal user intervention, while manual controls remain available for reproducible experiments. **Customizable color themes**, including dark, light, and system-adaptive modes, provide a consistent and accessible graphical environment across AIR Suite applications.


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

## Imprint, citation and licenses
**Author:**
Tobias Arlt  
**Institution:**
Helmholtz-Zentrum Berlin für Materialien und Energie (HZB)
Hahn-Meitner-Platz 1
14109 Berlin, Germany

**How to cite:**
Arlt, T. (2026). AIR Suite: Autonomous Image Restoration (Version 2.0.1) [Computer software].
DOI: 
https://github.com/t-arlt/AIR-Suite

**Licenses:**
- Software: Apache License 2.0. See the repository LICENSE and Apache-2.0 terms.
- Original documentation: Creative Commons Attribution 4.0 International (CC BY 4.0); see docs/DOCUMENTATION_LICENSE.md and the license terms.
- Third-party dependencies and imagery: Their respective licenses apply. Image and icon placeholders do not imply usage rights.