#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

: "${TI_MMDET_ROOT:=$HOME/edgeai-tensorlab-r11.0/edgeai-mmdetection}"
: "${ROAD_DAMAGE_DATA_ROOT:=$HOME/datasets/merged-road-damage-final-20261211}"
: "${ROAD_DAMAGE_WORK_DIR:=$HOME/training_runs/merged-road-damage-final-20261211}"
: "${TRAIN_VENV:=$HOME/.venvs/gemstone-train}"
: "${COCO_PRETRAINED:=$HOME/training_runs/rdd2022-yolox-s-lite-20261211/pretrained_compatible.pth}"
TRAIN_CONFIG="$ROAD_DAMAGE_WORK_DIR/ti_yolox_s_lite_merged_resolved.py"
CONFIG_BUILDER="$REPO_ROOT/training/build_merged_config.py"

if [[ ! -d "$TI_MMDET_ROOT" ]]; then
  echo "TI MMDetection checkout not found: $TI_MMDET_ROOT" >&2
  exit 2
fi
if [[ ! -x "$TRAIN_VENV/bin/python" ]]; then
  echo "Python virtual environment not found: $TRAIN_VENV" >&2
  exit 2
fi
if [[ ! -f "$COCO_PRETRAINED" ]]; then
  echo "COCO checkpoint not found: $COCO_PRETRAINED" >&2
  exit 2
fi
for required in \
  "$ROAD_DAMAGE_DATA_ROOT/annotations/instances_train.json" \
  "$ROAD_DAMAGE_DATA_ROOT/annotations/instances_val.json" \
  "$ROAD_DAMAGE_DATA_ROOT/annotations/instances_test.json"; do
  if [[ ! -f "$required" ]]; then
    echo "Prepared COCO annotation file not found: $required" >&2
    echo "Prepare the combined COCO dataset first." >&2
    exit 2
  fi
done

source "$TRAIN_VENV/bin/activate"
mkdir -p "$ROAD_DAMAGE_WORK_DIR"
export TI_MMDET_ROOT ROAD_DAMAGE_DATA_ROOT ROAD_DAMAGE_WORK_DIR
export ROAD_DAMAGE_PRETRAINED="$ROAD_DAMAGE_WORK_DIR/pretrained_compatible.pth"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export PYTHONPATH="$REPO_ROOT/training/ti_compat:$REPO_ROOT/training:$TI_MMDET_ROOT:$TI_MMDET_ROOT/../edgeai-modeloptimization/torchmodelopt${PYTHONPATH:+:$PYTHONPATH}"

python "$CONFIG_BUILDER" \
  --base-config "$TI_MMDET_ROOT/configs_edgeailite/yolox/yolox_s_lite.py" \
  --output "$TRAIN_CONFIG"

if [[ ! -f "$ROAD_DAMAGE_PRETRAINED" ]]; then
  python "$REPO_ROOT/training/prepare_ti_checkpoint.py" \
    --config "$TRAIN_CONFIG" \
    --source "$COCO_PRETRAINED" \
    --output "$ROAD_DAMAGE_PRETRAINED"
fi

cd "$TI_MMDET_ROOT"
if [[ "${ROAD_DAMAGE_SANITY:-0}" == "1" ]]; then
  echo "Starting the 2-epoch YOLOX-S-Lite sanity check. Progress will remain visible in this terminal."
else
  echo "Starting YOLOX-S-Lite training on the merged dataset. Progress will remain visible in this terminal."
fi
python -u tools/train.py \
  "$TRAIN_CONFIG" \
  --amp \
  --model-surgery 1 \
  --work-dir "$ROAD_DAMAGE_WORK_DIR"

