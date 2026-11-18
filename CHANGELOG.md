# Changelog

All notable AIR changes are documented here. The project uses semantic
versioning from AIR Suite v1.0.0 onward. Earlier AIR Trainer development stages
are retained for traceability.


## [2.0.3] - 2026-11-18 (GUI and monitoring update)

- Aligned the AIR Trainer header with the existing AIR Inference header:
  icon first, title second, Help and Settings on the right.
- Monitor GPU/VRAM utilization of all detected GPUs, independently of the
  selected training or inference devices.
- Added click-to-view data tables and optional CSV export to all shared
  Matplotlib graphs (system metrics, loss and training-parameter histories).
- Confirmed that Reload plug-ins rescans generators, networks and losses;
  retained existing selections and logged the scope of the reload.
- Added a Simple / Full settings toggle without altering Full-mode defaults
  or removing any parameters. Updated English operational help.
- Confirmed that additional generated datasets alone do not require GPU
  batch-size recalibration; changes in model, loss, patch and hardware can.

## [2.0.2] - 2026-11-11

### Source repair and compatibility

- Resolved 226 Git conflict blocks and repaired three manually interleaved
  Python modules that prevented the supplied v2.0.2 checkout from importing.
- Centralized author, institution and application versions in
  `air_core/version.py`; application identity modules are compatibility aliases.
- Removed legacy credit strings from Trainer console and training logs.

### GUI and appearance

- Simplified Trainer and Inference headers to display only their application
  names, with existing controls and icons retained.
- Removed author and institution from the Suite Launcher footer, and aligned
  version labels for both application cards.
- Standardized the bright palette between Suite, Trainer and Inference and
  applied saved launcher theme preferences when either tool starts.
- Replaced Trainer Settings Apply/Save actions with one Save button that
  persists, applies and closes the editor.

### Documentation

- Added an AI-assisted development disclosure to the English imprint.
- Preserved existing image, icon and asset paths and contents.

## [2.0.1] - 2026-11-11

### Trainer

- Added an independent, prominent **Automatic batch sizing** toggle
  immediately below the main **Autonomous training** switch.
- Always run an isolated CUDA batch-safety calibration at the start or
  resume of each CNN/loss candidate. This startup check is independent
  of automatic runtime batch adaptation.
- When runtime sizing is OFF, retain the calibrated or last-used batch
  across subsequent rounds; do not repeat runtime probes or VRAM ramps.
  Log initial calibration, the chosen batch and each ON/OFF transition.
- Keep manual learning rate, weight decay and per-GPU batch controls
  available at safe epoch boundaries; preserve checkpoint resume behavior.

### Inference

- Added **Automatic batch sizing** to the main GUI. When disabled,
  reuse the last compatible cached tile batch or configured fallback,
  without a new inference calibration. OOM recovery remains enabled.

### Appearance and documentation

- Added **System** (default), **Dark** (original palette) and **Bright**
  themes to launcher preferences, Trainer Settings and Inference Settings.
  Separate palettes preserve customized colors between modes.
- Added an English imprint with institutional contact address, GitHub,
  software citation, Apache-2.0 software license, CC-BY-4.0 documentation
  notice and a clearly identified *background* tomography DOI.
- Updated offline searchable parameter documentation, startup/resume
  batch calibration and training-mode tutorials. Removed the obsolete
  “Earlier AIR Trainer stages” section from the HTML help.
- Preserved image and icon paths for future artwork restoration.

## [2.0.0] - 2026-11-10

### Architecture

- Consolidated process-safe training controls into `air_core`.
- Removed the duplicated training-state initializer and reused the canonical
  checkpoint state template. Retained legacy import shims for external code.
- Retained existing network and loss plugin modules and checkpoint formats.

### Trainer

- Prominent autonomous/manual training toggle in the main GUI.
- Manual live controls for learning rate, weight decay and batch per GPU,
  applied at safe epoch boundaries.
- Manual training disables scientific adaptive mutation and automatic batch
  calibration while keeping multi-GPU DataParallel and checkpoint resume.
- Controlled stop never labels an incomplete epoch as completed.
- Reduced animated progress-bar height from 10 to 6 pixels.
- CLI switches `--manual` and `--autonomous`.

### Inference

- Streaming file traversal, callback-based CSV append, bounded batch summaries
  and reduced temporary confidence-map allocations.
- Full-image arrays are scoped to one worker processing call, with no
  long-lived image collection in the GUI/controller.

### Documentation and verification

- Preserved all 438 searchable trainer parameter values, default and schema
  range explanations; introduced a cross-page offline index.
- Added practical guides for training strategy, CNN/loss comparison, Resume,
  and task-specific applications.
- Added specific tests for runtime controls, streaming and guide integrity.

## AIR Suite v1.3.1

- Fixed Python 3.9 startup syntax error in the trainer controller caused by a multiline expression inside an f-string in the CUDA retry log path.
- No training, model, loss, generator, AIR Core, or inference behavior was otherwise changed.

## [1.3.0] - 2026-08-26

### Added

- Fair cumulative processed-sample budgets for every selected CNN/loss
  candidate.
- Simultaneous multi-selection of CNN and loss plug-ins for controlled
  architecture/objective benchmarking.
- Shared `air_core` training-budget, conservative batch-control and
  performance-telemetry modules.
- Detailed per-epoch timing, utilization and queue-depth records in JSONL and
  `training_overview.csv`.
- Configurable multi-process CPU generator pool through
  `generator.num_workers_gen`.
- GUI parameter tabs for network training, hardware and autonomous strategy
  histories.

### Changed

- Default DataLoader workers are 8 on Linux and 4 on Windows, with persistent
  workers and prefetching enabled.
- Batch size is no longer mutated by the scientific hyperparameter search. It
  changes only after repeated out-of-band VRAM measurements or after a
  hardware/architecture calibration change.
- Confirmed low/high VRAM conditions adjust batch size conservatively by 10%
  per epoch until the configured target band is reached.
- CNN comparison is based on equal cumulative samples seen rather than raw
  epoch counts alone.
- `DataParallel` behavior remains unchanged.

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
