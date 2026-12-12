#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

: "${TI_MMDET_ROOT:=$HOME/edgeai-tensorlab-r11.0/edgeai-mmdetection}"
: "${ROAD_DAMAGE_WORK_DIR:=$HOME/training_runs/merged-road-damage-final-20261211}"
: "${TRAIN_VENV:=$HOME/.venvs/gemstone-train}"
: "${CHECKPOINT:?Set CHECKPOINT to the selected best .pth checkpoint}"
: "${IMAGE:?Set IMAGE to an image to inspect}"

TRAIN_CONFIG="$ROAD_DAMAGE_WORK_DIR/ti_yolox_s_lite_merged_resolved.py"
OUT_DIR="${OUT_DIR:-$ROAD_DAMAGE_WORK_DIR/image_predictions}"
DEVICE="${DEVICE:-cuda:0}"
PRED_SCORE_THR="${PRED_SCORE_THR:-0.25}"

for required in "$TI_MMDET_ROOT/demo/image_demo.py" "$TRAIN_CONFIG" "$CHECKPOINT" "$IMAGE"; do
  if [[ ! -f "$required" ]]; then
    echo "Required inference input not found: $required" >&2
    exit 2
  fi
done
if [[ ! -x "$TRAIN_VENV/bin/python" ]]; then
  echo "Python virtual environment not found: $TRAIN_VENV" >&2
  exit 2
fi

source "$TRAIN_VENV/bin/activate"
mkdir -p "$OUT_DIR"
# MMEngine 0.10 checkpoints contain Python metadata; PyTorch 2.6+ otherwise
# defaults to weights-only loading. Only pass checkpoints from trusted sources.
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"
export PYTHONPATH="$SCRIPT_DIR/ti_compat:$SCRIPT_DIR:$TI_MMDET_ROOT:$TI_MMDET_ROOT/../edgeai-modeloptimization/torchmodelopt${PYTHONPATH:+:$PYTHONPATH}"

cd "$TI_MMDET_ROOT"
python -u demo/image_demo.py \
  "$IMAGE" \
  "$TRAIN_CONFIG" \
  --weights "$CHECKPOINT" \
  --out-dir "$OUT_DIR" \
  --device "$DEVICE" \
  --pred-score-thr "$PRED_SCORE_THR" \
  --print-result

echo "Annotated image and prediction output saved under: $OUT_DIR"
