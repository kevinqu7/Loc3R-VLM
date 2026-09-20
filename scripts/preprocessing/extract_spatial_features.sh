#!/bin/bash
# Usage: bash scripts/preprocessing/extract_spatial_features.sh [DATASET] [NUM_FRAMES] [NUM_GPUS]
#   DATASET    = auto (default) | scannet | scannetpp | arkitscenes | video
#   NUM_FRAMES = 32 (default)
#   NUM_GPUS   = 1 (default)
# Writes CUT3R camera-token caches; only camera_tokens enter the released fusion path.
set -e

DATASET="${1:-auto}"
NUM_FRAMES="${2:-32}"
NUM_GPUS="${3:-1}"
DATA_ROOT="${DATA_ROOT:-data}"

export PYTHONPATH="$(pwd):$PYTHONPATH"

CMD=(python scripts/preprocessing/extract_spatial_features.py \
    --data-root "$DATA_ROOT" \
    --dataset "$DATASET" \
    --precision fp16 \
    --num-frames "$NUM_FRAMES" \
    --num-gpus "$NUM_GPUS")

if [ -n "${SCENE_LIST:-}" ]; then
    CMD+=(--scene-list "$SCENE_LIST")
fi

"${CMD[@]}"
