#!/bin/bash
# Usage: bash scripts/eval/eval_beacon3d.sh [CKPT] [NUM_FRAMES]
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

python loc3r_vlm/eval/model_beacon3d.py \
    --model-path "$CKPT" \
    --num-frames "$NUM_FRAMES" \
    --data-root "$DATA_ROOT" \
    --dataset "$DATA_ROOT/evaluation/beacon3d/beacon3d_scannet_qa.json" \
    --output-path "$OUT_DIR/beacon3d_predictions.json"

python loc3r_vlm/eval/eval_beacon3d.py \
    --infer "$OUT_DIR/beacon3d_predictions.json" \
    --data "$DATA_ROOT/evaluation/beacon3d/beacon3d_scannet_qa.json" \
    --metadata "$DATA_ROOT/evaluation/beacon3d/beacon3d_metadata_scannet_qa.json" \
    --verbose
