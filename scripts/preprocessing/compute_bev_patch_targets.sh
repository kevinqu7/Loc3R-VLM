#!/bin/bash
# Usage: bash scripts/preprocessing/compute_bev_patch_targets.sh [DATASET] [NUM_FRAMES]
#   DATASET     = scannet (default) | scannetpp | arkitscenes
#   NUM_FRAMES  = 32 (default)
#
# Computes 2D (x,z) BEV targets for --layout_reconstruction_loss.
set -e

DATASET="${1:-scannet}"
NUM_FRAMES="${2:-32}"
NUM_WORKERS=0
DATA_ROOT="${DATA_ROOT:-data}"
SCENE_LIST="${SCENE_LIST:-scripts/preprocessing/scene_lists/${DATASET}.txt}"
export PYTHONPATH="$(pwd):$PYTHONPATH"

python scripts/preprocessing/compute_bev_patch_targets.py \
    --data-root "$DATA_ROOT" \
    --dataset "$DATASET" \
    --scene-list "$SCENE_LIST" \
    --num-frames "$NUM_FRAMES" \
    --num-workers "$NUM_WORKERS"
