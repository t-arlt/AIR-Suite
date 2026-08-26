#!/usr/bin/env bash
set -Eeuo pipefail

# AIR Suite v1.3.1 reference-environment installer for Linux.
# Usage:
#   ./install_linux_py39.sh [auto|cpu|cu118] [environment_name]

TARGET="${1:-auto}"
ENV_NAME="${2:-air_suite_py39}"
CONDA_ROOT="${HOME}/miniconda3"
CONDA_EXE="${CONDA_ROOT}/bin/conda"
INSTALLER="${TMPDIR:-/tmp}/Miniconda3-latest-Linux.sh"

case "$(uname -m)" in
    x86_64|amd64)
        ARCH="x86_64"
        ;;
    aarch64|arm64)
        ARCH="aarch64"
        ;;
    *)
        echo "ERROR: unsupported CPU architecture: $(uname -m)" >&2
        exit 2
        ;;
esac

if [[ "${TARGET}" == "auto" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        TARGET="cu118"
    else
        TARGET="cpu"
    fi
fi

case "${TARGET}" in
    cpu|cu118)
        ;;
    *)
        echo "ERROR: target must be auto, cpu, or cu118." >&2
        exit 3
        ;;
esac

if [[ "${ARCH}" != "x86_64" && "${TARGET}" == "cu118" ]]; then
    echo "ERROR: the CUDA 11.8 wheel target requires x86_64." >&2
    exit 4
fi

URL="https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-${ARCH}.sh"

printf '\n%s\n' "==============================================================="
printf '%s\n' "AIR Suite v1.3.1 - Python 3.9 reference environment"
printf '%-14s %s\n' "Environment:" "${ENV_NAME}"
printf '%-14s %s\n' "PyTorch:" "${TARGET}"
printf '%s\n\n' "==============================================================="

if [[ ! -x "${CONDA_EXE}" ]]; then
    if command -v curl >/dev/null 2>&1; then
        curl -fL --retry 3 --connect-timeout 20 "${URL}" -o "${INSTALLER}"
    elif command -v wget >/dev/null 2>&1; then
        wget --tries=3 --timeout=20 "${URL}" -O "${INSTALLER}"
    else
        echo "ERROR: curl or wget is required." >&2
        exit 5
    fi
    bash "${INSTALLER}" -b -p "${CONDA_ROOT}"
    rm -f "${INSTALLER}"
fi

if [[ ! -x "${CONDA_EXE}" ]]; then
    echo "ERROR: conda is unavailable after installation." >&2
    exit 6
fi

if [[ -x "${CONDA_ROOT}/envs/${ENV_NAME}/bin/python" ]]; then
    "${CONDA_EXE}" install -n "${ENV_NAME}" \
        --override-channels -c conda-forge \
        python=3.9 pip tk ca-certificates openssl -y
else
    "${CONDA_EXE}" create -n "${ENV_NAME}" \
        --override-channels -c conda-forge \
        python=3.9 pip tk ca-certificates openssl -y
fi

"${CONDA_EXE}" run -n "${ENV_NAME}" python -m pip install --upgrade \
    "pip<26" "setuptools<76" wheel

"${CONDA_EXE}" run -n "${ENV_NAME}" python -m pip install --upgrade \
    numpy==1.24.3 \
    Pillow==11.3.0 \
    scipy==1.13.1 \
    matplotlib==3.9.0 \
    tifffile==2023.8.12 \
    psutil==7.0.0 \
    numba==0.60.0

if [[ "${TARGET}" == "cu118" ]]; then
    TORCH_INDEX="https://download.pytorch.org/whl/cu118"
    TORCH_VERSION="2.7.1+cu118"
    VISION_VERSION="0.22.1+cu118"
else
    TORCH_INDEX="https://download.pytorch.org/whl/cpu"
    TORCH_VERSION="2.7.1"
    VISION_VERSION="0.22.1"
fi

"${CONDA_EXE}" run -n "${ENV_NAME}" python -m pip install --upgrade \
    "torch==${TORCH_VERSION}" \
    "torchvision==${VISION_VERSION}" \
    --index-url "${TORCH_INDEX}"

"${CONDA_EXE}" run -n "${ENV_NAME}" python -m pip check

"${CONDA_EXE}" run -n "${ENV_NAME}" python - <<'PY'
import sys
import tkinter

import matplotlib
import numba
import numpy
import PIL
import psutil
import scipy
import tifffile
import torch
import torchvision

print("Python:", sys.version)
print("NumPy:", numpy.__version__)
print("Pillow:", PIL.__version__)
print("SciPy:", scipy.__version__)
print("Matplotlib:", matplotlib.__version__)
print("tifffile:", tifffile.__version__)
print("psutil:", psutil.__version__)
print("Numba:", numba.__version__)
print("PyTorch:", torch.__version__)
print("torchvision:", torchvision.__version__)
print("CUDA available:", torch.cuda.is_available())
print("CUDA devices:", torch.cuda.device_count())
PY

cat <<EOF

===============================================================
Installation completed.

Activate:
  source "${CONDA_ROOT}/bin/activate" "${ENV_NAME}"

Start AIR Suite:
  python run_suite.py

Direct starts:
  python run_trainer.py
  python run_inference.py
===============================================================
EOF
