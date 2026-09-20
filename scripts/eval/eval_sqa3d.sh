#!/bin/bash
# Usage: bash scripts/eval/eval_sqa3d.sh [CKPT] [NUM_FRAMES]
# Run from the repository root.
set -e

CKPT="${1:-${CKPT:-loc3r-vlm-llava}}"
NUM_FRAMES="${2:-32}"
NAME=$(basename "$CKPT")
DATA_ROOT="${DATA_ROOT:-data}"
OUT_DIR="results/$NAME"
export PYTHONPATH="$(pwd):$PYTHONPATH"

mkdir -p "$OUT_DIR"

python loc3r_vlm/eval/model_sqa3d.py \
    --model-path "$CKPT" \
    --num-frames "$NUM_FRAMES" \
    --data-root "$DATA_ROOT" \
    --dataset "$DATA_ROOT/evaluation/sqa3d/sqa3d_test.json" \
    --output-path "$OUT_DIR/sqa3d_predictions.json"

# Answer accuracy (EM / EM-R, per-category). The situation-head metrics
# (Acc@0.5/1/2m, Acc@15/30/45deg) come from
# scripts/eval/eval_sqa3d_localization.sh.
python loc3r_vlm/eval/eval_sqa3d.py \
    --pred_json_path "$OUT_DIR/sqa3d_predictions.json" \
    --gt_json_path "$DATA_ROOT/evaluation/sqa3d/sqa3d_test.json"
