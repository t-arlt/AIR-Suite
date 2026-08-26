# Contributing to AIR Suite

AIR Suite v1.3.1 contains AIR Trainer, AIR Inference Studio & Batch Processor,
and the shared AIR Core library. Contributions that improve scientific
quality, reproducibility, stability, documentation or usability are welcome.

## Development environment

Use Python 3.9 and the pinned packages in `requirements.txt`. CUDA development
targets the PyTorch CUDA 11.8 build.

## Coding rules

- Follow PEP 8 and keep Python lines at or below 88 characters.
- Use descriptive names and type hints where practical.
- Keep GUI modules free of PyTorch imports and CUDA initialization.
- Keep CUDA work inside disposable child processes.
- Put shared task, TIFF, normalization, plug-in, provenance and model-selection
  logic in `air_core`, not in only one application.
- Update English documentation and tests for user-visible changes.
- Preserve backward compatibility or document an explicit migration path.

## Shared compatibility contract

Trainer and Inference must use the same:

- `TaskSpec` definition and channel semantics;
- `net_*.py` implementation;
- TIFF loading and restoration functions;
- normalization policy serialized in checkpoints;
- checkpoint provenance schema;
- model architecture signature rules;
- fair processed-sample budgets and candidate identities;
- conservative VRAM-driven batch control;
- shared performance telemetry field names.

Changes to shared modules require tests for both applications. Batch size must
remain a hardware-control parameter and must not be added to the scientific
hyperparameter mutation ranges.

## How to add a network

1. Copy `air_trainer/plugins/templates/template_network.py` to
   `air_trainer/plugins/networks/net_<name>.py`.
2. Provide a literal `PLUGIN_INFO` dictionary with a unique name, display
   name, version, description and compatible tasks.
3. Implement `build_model(input_channels, output_channels, base_channels)`.
4. Implement `get_model_requirements()` and declare the input-size multiple.
5. Return a tensor shaped `[B, 2, H, W]`: channel 0 is the task-specific mask
   logit and channel 1 is the restored-image logit.
6. Support CPU, CUDA, AMP and arbitrary valid spatial sizes.
7. Never modify an existing plug-in architecture incompatibly. Use a new
   plug-in name/version so old checkpoints remain loadable.
8. Run the plug-in contract, CPU forward and checkpoint compatibility tests.
9. Document architecture, strengths, limitations and intended tasks.

## How to add a generator

1. Copy `air_trainer/plugins/templates/template_generator.py` to
   `air_trainer/plugins/generators/gen_<name>.py`.
2. Define literal `PLUGIN_INFO`, including compatible tasks.
3. Implement `get_default_parameters()` with JSON-compatible values.
4. Implement the required `Generator` interface and honor the stop event.
5. Produce synchronized IMAGE, GT, MASK and JSON records.
6. Write files atomically and publish IMAGE last so the dataset index never
   sees incomplete samples.
7. Support deterministic seeds and the documented TIFF data types.
8. Describe what the mask represents and which physical effects are modeled
   or deliberately omitted.
9. Add generator contract and reduced-size smoke tests.

## How to add a loss function

1. Copy `air_trainer/plugins/templates/template_loss.py` to
   `air_trainer/plugins/losses/loss_<name>.py`.
2. Define literal `PLUGIN_INFO` with compatible tasks.
3. Implement `get_default_parameters()`.
4. Implement `loss_per_sample(...)` and return one differentiable value per
   batch item, shape `[B]`.
5. Avoid in-place modification of input tensors.
6. Respect runtime mask, image and detail scales when applicable.
7. Document every component, expected range, advantages and failure modes.
8. Add CPU backward tests for all supported tasks.

## How to add or change a task

A new restoration task requires a formal entry in `air_core.tasks`, including
input/output channels, mask meaning, restoration-channel meaning, default loss,
selection profile, compatible generators and output prefix. Add compatible
network/loss/generator metadata, Trainer and Inference tests, documentation and
checkpoint migration notes.

## How to add a selection profile

Add a named `SelectionProfile` in `air_core.selection` with explicit metric
weights and directions. Explain the intended scientific use. Add ranking tests
that include missing metrics so legacy checkpoints cannot win solely because
of incomplete records.

## Pull requests

Include:

- concise description and scientific/technical motivation;
- affected tasks, plug-ins and applications;
- CPU test results;
- CUDA and multi-GPU results when relevant;
- benchmark conditions for performance claims;
- screenshots for GUI changes;
- documentation updates;
- compatibility, provenance and migration notes.

## Testing

Before submission, run:

```bash
python -m compileall .
python tests/run_all.py
python tests/run_all.py --full
```

On NVIDIA hardware, also run the Trainer and Inference CUDA hardware tests.
Confirm that a failed CUDA worker terminates completely and releases VRAM.

## Scientific contributions

New restoration methods should document physical/statistical motivation,
training and validation data, metrics, limitations, failure modes, transfer
assumptions and peer-reviewed references where applicable.

## License

By contributing, you agree that your contribution will be distributed under
the repository license.
