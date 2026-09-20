#!/bin/bash
# Usage: bash scripts/eval/eval_msr3d.sh [CKPT] [NUM_FRAMES]
# Run from the repository root.
#
# NOTE: the scoring step scores unmatched answers with a GPT judge and needs
# OPENAI_API_KEY. Inference runs without it, and exact matches never reach the
# judge. Scoring is skipped if the metric json already exists.
set -e

CKPT="${1:-${CKPT:-loc3r-vlm-llava}}"
NUM_FRAMES="${2:-32}"
NAME=$(basename "$CKPT")
DATA_ROOT="${DATA_ROOT:-data}"
OUT_DIR="results/$NAME"
export PYTHONPATH="$(pwd):$PYTHONPATH"

mkdir -p "$OUT_DIR"

python loc3r_vlm/eval/model_msr3d.py \
    --model-path "$CKPT" \
    --num-frames "$NUM_FRAMES" \
    --data-root "$DATA_ROOT" \
    --dataset "$DATA_ROOT/evaluation/msqa/msqa_scannet_test_textonly.json" \
    --output-path "$OUT_DIR/msr3d_predictions.json"

python loc3r_vlm/eval/eval_msr3d.py --infer "$OUT_DIR/msr3d_predictions.json" --verbose
