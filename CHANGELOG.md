# Changelog

All notable AIR changes are documented here. The project uses semantic
versioning from AIR Suite v1.0.0 onward. Earlier AIR Trainer development stages
are retained for traceability.

## [1.2.0] - 2026-08-19

### Added

- Expanded AIR Suite launcher with Preferences, Help and manual Refresh controls.
- Reference-environment overview for Python, pinned packages and NVIDIA CUDA-driver capability with green/yellow/red status text.
- Launcher system-information panel with physical/logical CPU cores, total/available/free RAM and NVIDIA GPU names, VRAM and driver data.
- User-writable launcher preferences stored under the user profile.
- Dedicated launcher and diagnostics help page.
- Complete headless CLI option reference for AIR Trainer and AIR Inference.

### Changed

- AIR Suite version advanced to 1.2.0 according to semantic versioning.
- Requirements, overview, CLI/API and CUDA/headless documentation now cross-reference launcher diagnostics and workload-level CUDA tests.

## [1.1.0] - 2026-08-19

### Added

- Shared `air_core` library for task specifications, plug-in discovery, TIFF
  handling, normalization, model selection, provenance and run manifests.
- Formal `TaskSpec` contracts for denoising, motion-artifact correction and
  ring-artifact correction.
- Checkpoint provenance schema and human-readable `.manifest.json` sidecars.
- Exact model-input training normalization loaded from the checkpoint.
- Multi-metric model-selection profiles and expanded model comparison.
- Architecture-signature compatibility checks that tolerate harmless source
  formatting changes while rejecting incompatible state structures.
- Reproducible inference `run_manifest.json` and extended per-image CSV fields.
- Formal `InferenceConfig`, `ModelSelectionConfig` and `InferenceEngine` API.
- Complete run configuration through `--config` for headless processing.
- Mouse-wheel preview zoom centered on the cursor.
- Image and model counts next to the respective Browse buttons.

### Fixed

- Inference GUI device status now reflects selected GPUs before processing.
- Legacy or reformatted network plug-ins no longer cause a false hash-mismatch
  preview failure when their architecture is unchanged.
- Tk variables are no longer read from the model-scan background thread.
- Edge error is recorded consistently in Trainer history and provenance.

## [1.0.0] - 2026-08-19

- Combined AIR Trainer v06 and AIR Inference Studio & Batch Processor in one
  repository.
- Shared network plug-ins and TIFF handling.
- Recursive batch inference, model ranking, confidence maps, CSV logs,
  CPU/CUDA/multi-GPU processing and unified documentation.

## AIR Trainer stage 06

- Ring-artifact task and generator.
- Radial-gradient loss and expanded standard loss plug-ins.

## AIR Trainer stage 05

- Selectable loss-function plug-ins and task-specific objective families.

## AIR Trainer stage 04

- External PNG branding, indexed previews, real-data previews and improved
  interactive GUI output.

## AIR Trainer stage 03

- Adaptive closed-loop training, CSV history, CNN tournament, dynamic patch,
  batch and width control, and headless CLI.

## AIR Trainer stage 02

- Modular package structure, improved settings, asynchronous producer and
  isolated CUDA workers.

## AIR Trainer stage 01

- Unified restoration training with generator and CNN plug-ins.
