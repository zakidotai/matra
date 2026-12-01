#!/usr/bin/env bash
# Create the MatSKRAFT extract env on scratch (home quota is tight).
set -euo pipefail

PREFIX="${MATRA_ENV_PREFIX:-/scratch4/mshiel10/mzaki4/envs/matskraft}"
PKGS="${CONDA_PKGS_DIRS:-/scratch4/mshiel10/mzaki4/envs/.pkgs}"
ROOT="$(cd "$(dirname "$0")/.." && pwd)"

export CONDA_PKGS_DIRS="$PKGS"
mkdir -p "$PKGS" "$(dirname "$PREFIX")"

source "$(conda info --base)/etc/profile.d/conda.sh"

if [[ ! -x "$PREFIX/bin/python" ]]; then
  echo "Creating conda env at $PREFIX"
  conda create --prefix "$PREFIX" python=3.9 -y
else
  echo "Env already exists at $PREFIX"
fi

# Keep pip caches on scratch too
export PIP_CACHE_DIR="${PIP_CACHE_DIR:-/scratch4/mshiel10/mzaki4/envs/.pip-cache}"
mkdir -p "$PIP_CACHE_DIR"

echo "Installing PyTorch 2.4 + CUDA 12.4, DGL, torch-scatter"
"$PREFIX/bin/python" -m pip install --upgrade pip
"$PREFIX/bin/python" -m pip install torch==2.4.0 --index-url https://download.pytorch.org/whl/cu124
"$PREFIX/bin/python" -m pip install dgl==2.4.0 -f https://data.dgl.ai/wheels/torch-2.4/cu124/repo.html
"$PREFIX/bin/python" -m pip install torch-scatter==2.1.2 -f https://data.pyg.org/whl/torch-2.4.0+cu124.html
"$PREFIX/bin/python" -m pip install -r "$ROOT/MatSKRAFT/requirements.txt"
"$PREFIX/bin/python" -m pip install -e "$ROOT"

echo
echo "Env ready: $PREFIX"
echo "  export MATRA_EXTRACT_PYTHON=$PREFIX/bin/python"
echo "  conda activate $PREFIX"
