# AIR Trainer v1.3.1

<small>Autonomous Image Restoration Trainer</small>

**Author:** Tobias Arlt, Helmholtz-Zentrum Berlin

AIR Trainer is a plug-in-based training environment for paired TIFF
restoration. It supports denoising, CT motion-artifact correction and
ring-artifact correction with existing data, continuously generated synthetic
data, or a combination of both. Version 1.3.0 adds fair equal-sample
CNN/loss benchmarking, conservative VRAM-driven batch control, multiple CPU
generator workers and detailed GPU-pipeline performance telemetry.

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

## Start

Windows:

```bat
start_windows.bat
```

Linux:

```bash
chmod +x start_linux.sh
./start_linux.sh
```

Headless / SSH:

```bash
python run_trainer.py --headless --task denoising --data-mode generate   --generator noise_denoising_microstructures   --losses denoising_detail_preserving --networks all --gpus all
```

## Documentation

Open [`docs/index.html`](docs/index.html) in a browser.

- [Requirements and installation](docs/requirements.html)
- [How to operate](docs/operation.html)
- [Outputs and data layout](docs/outputs.html)
- [CUDA, multi-GPU and headless use](docs/cuda_headless.html)
- [Networks](docs/networks.html)
- [Generators](docs/generators.html)
- [Loss functions](docs/losses.html)
- [Parameter reference](docs/parameters.html)
- [Adding custom plug-ins](docs/extending.html)
- [Troubleshooting](docs/troubleshooting.html)

## Core plug-in conventions

- `net_*.py` for CNN architectures
- `gen_*.py` for synthetic data generators
- `loss_*.py` for selectable objectives

Use `python run_trainer.py --list-plugins` to inspect all detected components.

## Scientific use

Restoration results must be validated on representative experimental data. A visually plausible output is not proof that small structures, phase boundaries or quantitative intensities are correct.
