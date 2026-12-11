#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"

: "${TI_MMDET_ROOT:=$HOME/edgeai-tensorlab-r11.0/edgeai-mmdetection}"
: "${ROAD_DAMAGE_DATA_ROOT:=${RDD2022_DATA_ROOT:-$HOME/datasets/rdd2022_ti}}"
: "${ROAD_DAMAGE_WORK_DIR:=${RDD2022_WORK_DIR:-$HOME/training_runs/road-damage-yolox-s-lite}}"
: "${TRAIN_VENV:=$HOME/.venvs/gemstone-train}"
: "${COCO_PRETRAINED:?Set COCO_PRETRAINED to the official TI YOLOX-S-Lite COCO checkpoint}"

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
  "$ROAD_DAMAGE_DATA_ROOT/annotations/instances_val.json"; do
  if [[ ! -f "$required" ]]; then
    echo "Prepared COCO annotation file not found: $required" >&2
    echo "Run training/prepare_rdd2022_coco.py first." >&2
    exit 2
  fi
done

source "$TRAIN_VENV/bin/activate"
mkdir -p "$ROAD_DAMAGE_WORK_DIR"
export TI_MMDET_ROOT ROAD_DAMAGE_DATA_ROOT ROAD_DAMAGE_WORK_DIR
export RDD2022_DATA_ROOT="$ROAD_DAMAGE_DATA_ROOT"
export RDD2022_WORK_DIR="$ROAD_DAMAGE_WORK_DIR"
export RDD2022_PRETRAINED="$ROAD_DAMAGE_WORK_DIR/pretrained_compatible.pth"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-2}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-2}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-2}"
export PYTHONPATH="$REPO_ROOT/training/ti_compat:$REPO_ROOT/training:$TI_MMDET_ROOT${PYTHONPATH:+:$PYTHONPATH}"

if [[ ! -f "$RDD2022_PRETRAINED" ]]; then
  python "$REPO_ROOT/training/prepare_ti_checkpoint.py" \
    --config "$REPO_ROOT/training/ti_yolox_s_lite_rdd2022.py" \
    --source "$COCO_PRETRAINED" \
    --output "$RDD2022_PRETRAINED"
fi

cd "$TI_MMDET_ROOT"
echo "Starting YOLOX-S-Lite fine-tuning. Progress will remain visible in this terminal."
python -u tools/train.py \
  "$REPO_ROOT/training/ti_yolox_s_lite_rdd2022.py" \
  --amp \
  --model-surgery 1 \
  --work-dir "$RDD2022_WORK_DIR"
