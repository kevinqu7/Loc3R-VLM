#!/bin/bash
# Usage: bash scripts/eval/eval_vsibench.sh [CKPT] [NUM_FRAMES]
# Run from the repository root.
set -e

CKPT="${1:-${CKPT:-loc3r-vlm-llava}}"
NUM_FRAMES="${2:-32}"
NAME=$(basename "$CKPT")
DATA_ROOT="${DATA_ROOT:-data}"
OUT_DIR="results/$NAME"
export PYTHONPATH="$(pwd):$(pwd)/thinking_in_space:$PYTHONPATH"

mkdir -p "$OUT_DIR"

LMMS_EVAL_LAUNCHER=python python -m lmms_eval \
    --model llava_vid \
    --tasks vsibench \
    --model_args "pretrained=$CKPT,conv_template=qwen_1_5,max_frames_num=$NUM_FRAMES,data_root=$DATA_ROOT" \
    --batch_size 1 \
    --log_samples \
    --output_path "$OUT_DIR"
