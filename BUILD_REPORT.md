# AIR Suite v2.0.1 — Build and verification notes

This is a controlled refactor of the uploaded AIR Suite v1.3.1 release. The
original five U-Net network plugin sources are **bit-identical** to the
uploaded baseline; their trained weights remain compatible if the original
architecture, plug-in and checkpoint contracts are respected.

## Shared AIR Core

- `training_controls.py`: atomic GUI-to-worker settings with validation.
- Existing `TaskSpec`, TIFF, normalization, network-state and provenance
  utilities remain the common source for Trainer and Inference.
- The duplicate worker-side state initializer has been removed in favor of
  the canonical checkpoint-state constructor.
- Legacy re-export imports are retained intentionally for user plug-ins.

## Trainer

- Prominent autonomous/manual toggle and three direct manual controls.
- Epoch-boundary-only changes for LR, weight decay and batch/GPU.
- Normal active CUDA child processes remain isolated; DataParallel preserved.
- On controlled interruption, the last completed epoch checkpoint remains
  intact. Any partial optimizer updates from the unfinished epoch are
  discarded on resume, not merged into the completed model.
- The animated progress bar is thinner, but uses the same implementation.

## Inference

- Recursive discovery is streamed rather than serialized as a file list.
- A CSV row is appended immediately for each processed file.
- `InferenceRunResult.rows` is empty for large folder runs by design;
  consume `inference_log.csv` to obtain the records.
- Plotting reads CSV in two passes and uses at most 1024 bins; memory growth
  is independent of the number of processed TIFF images.
- Confidence calculations reuse buffers. Multi-GPU DataParallel unchanged.

## Documentation

- English help and new guided workflows.
- All 483 trainer parameters are indexed for offline search by path,
  description, default value and schema range where known.
- Existing local parameter-table filters remain operational.
- Artwork references remain intact. Images may be added later.

## Changes in v2.0.1

- Independent Trainer main-window runtime auto-batch switch. Isolated safety
  calibration still occurs for each CNN/loss candidate on start and resume,
  even when runtime adaptation is disabled. With runtime sizing OFF, the
  selected batch remains fixed by automatic control across rounds, apart
  from explicit manual changes or emergency OOM recovery.
- Inference main-window batch switch: cached matching size or configured
  fallback when OFF; no new isolated calibration process.
- Consistent System/Dark/Bright theme selector across launcher, Trainer and
  Inference; System is the saved default. Original dark palette preserved.
- English imprint and version-specific citation, institutional address,
  licenses, related scientific DOI, restored parameter search and updated
  workflows, with all icon/image links preserved.

## Validation limitations

The individually completed CPU integration, multi-loss, plugin, offline
documentation, appearance and GUI Xvfb tests are recorded in
`BUILD_VALIDATION.json`. The combined test runner was not used as a release
gate. NVIDIA GPUs and Windows were unavailable for live stress testing. Run
`tests/cuda_hardware_test.py` and `tests/inference_cuda_hardware_test.py`
on the target machine before production use.
