#!/bin/bash
# Usage: bash scripts/eval/eval_sqa3d_localization.sh [CKPT] [NUM_FRAMES]
# Run from the repository root.
#
# SQA3D situation localization: runs the situation head over the same questions
# and situations as eval_sqa3d.sh, but skips answer generation.
set -e

CKPT="${1:-${CKPT:-loc3r-vlm-llava}}"
NUM_FRAMES="${2:-32}"
NAME=$(basename "$CKPT")
DATA_ROOT="${DATA_ROOT:-data}"
OUT_DIR="results/$NAME"
export PYTHONPATH="$(pwd):$PYTHONPATH"

mkdir -p "$OUT_DIR"

python loc3r_vlm/eval/model_sqa3d_localization.py \
    --model-path "$CKPT" \
    --num-frames "$NUM_FRAMES" \
    --data-root "$DATA_ROOT" \
    --dataset "$DATA_ROOT/evaluation/sqa3d/sqa3d_test.json" \
    --output-path "$OUT_DIR/sqa3d_localization_predictions.json"

python loc3r_vlm/eval/eval_sqa3d_localization.py \
    --pred_json_path "$OUT_DIR/sqa3d_localization_predictions.json" \
    --gt_json_path "$DATA_ROOT/evaluation/sqa3d/sqa3d_test.json" \
    --data-root "$DATA_ROOT"

# Optional interactive comparison (ground truth in green, prediction in blue):
# python loc3r_vlm/eval/eval_sqa3d_localization.py \
#     --pred_json_path "$OUT_DIR/sqa3d_localization_predictions.json" \
#     --data-root "$DATA_ROOT" \
#     --visualize-question-id 220602000002
