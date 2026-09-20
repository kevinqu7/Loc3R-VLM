#!/bin/bash
# Usage: bash scripts/train/train_loc3r.sh [NUM_GPUS]
# Run from the repository root.
set -e

NUM_GPUS="${1:-8}"
MASTER_ADDR="${MASTER_ADDR:-localhost}"
MASTER_PORT="${MASTER_PORT:-30000}"
GRAD_ACC="${GRAD_ACC:-8}"

# The released run was on V100s, which cannot run FlashAttention-2 and have no bf16,
# hence sdpa + fp16. Both work unchanged on newer cards, so they stay the defaults to
# keep the run reproducible. On Ampere or later you may prefer:
#   ATTN=flash_attention_2 PRECISION=bf16 bash scripts/train/train_loc3r.sh
# which trains faster but will not exactly reproduce the released checkpoint.
ATTN="${ATTN:-sdpa}"
PRECISION="${PRECISION:-fp16}"

DATA_ROOT="${DATA_ROOT:-data}"
IMAGE_FOLDER="$DATA_ROOT"
DATA_YAML="scripts/train/train_data.yaml"

OUTPUT_DIR="${OUTPUT_DIR:-checkpoints}"

# --- model -----------------------------------------------------------------
VISION_MODEL_VERSION="google/siglip-so400m-patch14-384"
PROMPT_VERSION="qwen_1_5"
PREV_STAGE_CHECKPOINT="lmms-lab/LLaVA-Video-7B-Qwen2"
RUN_NAME="${RUN_NAME:-loc3r_vlm}"

echo "run           : $RUN_NAME"
echo "gpus          : $NUM_GPUS   (effective batch = $((NUM_GPUS * GRAD_ACC)))"
echo "data root     : $DATA_ROOT"
echo "output dir    : $OUTPUT_DIR"
echo "attn/precision: $ATTN / $PRECISION"

ACCELERATE_CPU_AFFINITY=1 torchrun \
    --nproc_per_node="$NUM_GPUS" \
    --nnodes=1 \
    --node_rank=0 \
    --master_addr="$MASTER_ADDR" \
    --master_port="$MASTER_PORT" \
    loc3r_vlm/train/train_mem.py \
    --deepspeed scripts/zero2_offload.json \
    --model_name_or_path $PREV_STAGE_CHECKPOINT \
    --version $PROMPT_VERSION \
    --vision_tower $VISION_MODEL_VERSION \
    --attn_implementation $ATTN \
    --spatial_tower cut3r \
    --fusion_block only_camera_mlp \
    --spatial_tower_select_feature camera_tokens \
    --spatial_feature_dim 768 \
    --layout_reconstruction_loss True \
    --layout_reconstruction_head linear \
    --layout_reconstruction_type gaussian_nll \
    --layout_reconstruction_weight 0.05 \
    --situation_position_head two_layer_gelu \
    --situation_position_type gaussian_nll \
    --situation_orientation_head two_layer_gelu \
    --situation_orientation_type classification \
    --situation_orientation_sigma 2.0 \
    --situation_orientation_num_bins 36 \
    --situation_modeling_weight 0.075 \
    --situation_position_weight 1 \
    --situation_orientation_weight 3.5 \
    --data_root "$DATA_ROOT" \
    --data_path $DATA_YAML \
    --image_folder $IMAGE_FOLDER \
    --mm_tunable_parts="mm_mlp_adapter,mm_language_model,fusion_block" \
    --mm_projector_type mlp2x_gelu \
    --mm_vision_select_layer -2 \
    --mm_use_im_start_end False \
    --mm_use_im_patch_token False \
    --group_by_modality_length True \
    --image_aspect_ratio anyres_max_9 \
    --image_grid_pinpoints "(1x1),...,(6x6)" \
    --mm_patch_merge_type spatial_unpad \
    --mm_newline_position grid \
    --mm_spatial_pool_stride 2 \
    --frames_upbound 32 \
    --force_sample True \
    --run_name $RUN_NAME \
    --output_dir "$OUTPUT_DIR/$RUN_NAME" \
    --num_train_epochs 1 \
    --per_device_train_batch_size 1 \
    --gradient_accumulation_steps "$GRAD_ACC" \
    --save_strategy "steps" \
    --save_steps 100 \
    --save_total_limit 1 \
    --learning_rate 1e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --$PRECISION True \
    --logging_steps 1 \
    --model_max_length 32768 \
    --gradient_checkpointing True \
    --dataloader_num_workers 6 \
    --dataloader_drop_last True \
    --lazy_preprocess True \
    --report_to wandb
