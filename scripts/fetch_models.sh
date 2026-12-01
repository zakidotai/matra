#!/usr/bin/env bash
# Copy MatSKRAFT/DiSCoMaT GNN weights into ./models (gitignored, ~1.6 GB).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${MATRA_MODELS_DIR:-$ROOT/models}"
mkdir -p "$DEST"

CANDIDATES=(
  "${DISCOMAT_MODELS:-/home/mzaki4/github/DiSCoMaT/code/inference/models}"
  "$ROOT/inference/DiSCoMaT/code/inference/models"
)

SRC=""
for d in "${CANDIDATES[@]}"; do
  if [[ -f "$d/model_gnn1_discomat_1.bin" ]]; then
    SRC="$d"
    break
  fi
done

if [[ -z "$SRC" ]]; then
  cat <<EOF
Could not find GNN weights.
Place these three files in: $DEST
  model_gnn1_discomat_1.bin
  model_gnn2_discomat_0.bin
  best_model_2.bin   (or pegamat_2.bin)
Or set DISCOMAT_MODELS to the directory that contains them.
EOF
  exit 1
fi

echo "Copying weights from $SRC -> $DEST"
cp -n "$SRC/model_gnn1_discomat_1.bin" "$DEST/" || true
cp -n "$SRC/model_gnn2_discomat_0.bin" "$DEST/" || true
if [[ -f "$SRC/pi_predictor.pkl" ]]; then
  cp -n "$SRC/pi_predictor.pkl" "$DEST/" || true
fi
if [[ -f "$SRC/pegamat_2.bin" ]]; then
  cp -n "$SRC/pegamat_2.bin" "$DEST/" || true
  if [[ ! -f "$DEST/best_model_2.bin" ]]; then
    ln -sfn pegamat_2.bin "$DEST/best_model_2.bin"
  fi
fi
ls -lh "$DEST"
echo "Done."
