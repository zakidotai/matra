#!/bin/bash

# MatSKRAFT Environment Setup Script
# Python 3.9. DGL 2.1.0 (newest Linux wheel on PyPI) is built for PyTorch <= 2.2.1.
#
# On this cluster, conda comes from the anaconda3 module, which is only
# available after a compatible gcc module is loaded:
#   gcc/9.3.0
#   anaconda3/2024.02-1

set -euo pipefail

ENV_PREFIX="${ENV_PREFIX:-/home/jhu/mzaki4/scratch_mshiel10/mzaki4/envs/matra}"

if ! command -v module >/dev/null 2>&1; then
    if [ -f /etc/profile.d/modules.sh ]; then
        # shellcheck disable=SC1091
        source /etc/profile.d/modules.sh
    elif [ -f /usr/share/lmod/lmod/init/bash ]; then
        # shellcheck disable=SC1091
        source /usr/share/lmod/lmod/init/bash
    fi
fi

if command -v module >/dev/null 2>&1; then
    module load gcc/9.3.0
    module load anaconda3/2024.02-1
fi

# Initialize conda for script context
source "$(conda info --base)/etc/profile.d/conda.sh"

mkdir -p "$(dirname "${ENV_PREFIX}")"

# Create and activate environment at the scratch prefix (name: matra)
if [ ! -d "${ENV_PREFIX}" ]; then
    conda create -p "${ENV_PREFIX}" python=3.9 -y
fi
conda activate "${ENV_PREFIX}"

# PyTorch 2.2.1 + CUDA 12.1. DGL 2.1.0 ships tensoradapter/graphbolt
# binaries only through torch 2.2.1, and the CUDA 12.4 DGL wheels are not
# reachable from this cluster. CUDA 12.1 wheels run on newer drivers.
pip install torch==2.2.1 --index-url https://download.pytorch.org/whl/cu121

# Newest DGL with a Python 3.9 Linux wheel. MatSKRAFT needs dgl.graph and
# dgl.nn.GATConv. torchdata 0.7.1 still provides torchdata.datapipes and
# imports cleanly on PyTorch 2.2.1.
pip install "dgl==2.1.0" "torchdata==0.7.1"

# torch-scatter for PyTorch 2.2.1 + CUDA 12.1. Force reinstall so a wheel
# built for a different torch version is not left in place.
pip install --force-reinstall --no-deps torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.2.1+cu121.html

# Install remaining dependencies
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
pip install -r "${SCRIPT_DIR}/requirements.txt"

echo "MatSKRAFT environment setup complete: ${ENV_PREFIX}"
