#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
: "${TI_MMDET_ROOT:=$HOME/edgeai-tensorlab-r11.0/edgeai-mmdetection}"
: "${ROAD_DAMAGE_WORK_DIR:=$HOME/training_runs/final-road-damage-v2}"
: "${TRAIN_VENV:=$HOME/.venvs/gemstone-train}"
: "${CHECKPOINT:?Set CHECKPOINT to the selected best .pth checkpoint}"
: "${IMAGE:?Set IMAGE to an image to inspect}"

TRAIN_CONFIG="$ROAD_DAMAGE_WORK_DIR/ti_yolox_s_lite_merged_resolved.py"
OUT_DIR="${OUT_DIR:-$ROAD_DAMAGE_WORK_DIR/image_predictions}"
PREDICTIONS="$OUT_DIR/predictions.pkl"
SINGLE_IMAGE_COCO="$OUT_DIR/single_image_coco.json"

for required in \
  "$TI_MMDET_ROOT/tools/test.py" \
  "$TRAIN_CONFIG" \
  "$CHECKPOINT" \
  "$IMAGE"; do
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

python "$SCRIPT_DIR/make_single_image_coco.py" \
  --image "$IMAGE" \
  --output "$SINGLE_IMAGE_COCO"

cd "$TI_MMDET_ROOT"
python -u tools/test.py \
  "$TRAIN_CONFIG" \
  "$CHECKPOINT" \
  --model-surgery 1 \
  --work-dir "$OUT_DIR" \
  --show-dir "$OUT_DIR/visuals" \
  --out "$PREDICTIONS" \
  --cfg-options \
  "test_dataloader.dataset.ann_file=$SINGLE_IMAGE_COCO" \
  "test_dataloader.dataset.data_root=" \
  "test_dataloader.dataset.data_prefix.img=" \
  "test_evaluator.ann_file=$SINGLE_IMAGE_COCO"

echo "Annotated image saved under: $OUT_DIR/visuals"
echo "Raw predictions saved to: $PREDICTIONS"

