#!/bin/bash
# Experiment F: restore the old GeometryBranch + concat FeatureFusion and
# change only old hard patch assignment to block-12 bilinear sampling.
# All datasets are single-view; RGB/DINO remain training-only.

set -euo pipefail

PROJECT_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PYTHON:-"$PROJECT_ROOT/.conda/3eed/bin/python"}
DINOV3_MODEL=${DINOV3_MODEL:-"$PROJECT_ROOT/pretrained/dinov3-vitb16-pretrain-lvd1689m"}
DINO_WEIGHT=${DINO_WEIGHT:-1.0}
LOG_DIR=${LOG_DIR:-"logs_dinov3_expF_oldfusion_bilinear"}

if [[ ! -f "$DINOV3_MODEL/config.json" || ! -f "$DINOV3_MODEL/model.safetensors" ]]; then
    echo "DINOv3-B/16 model is incomplete: $DINOV3_MODEL" >&2
    echo "Extract dinov3-vitb16-pretrain-lvd1689m from dinov3.zip first." >&2
    exit 1
fi

export HF_HOME=${HF_HOME:-"$PROJECT_ROOT/.cache/huggingface"}
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

cd "$PROJECT_ROOT"
CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
TORCH_DISTRIBUTED_DEBUG=INFO \
"$PY" -m torch.distributed.run --nproc_per_node 1 --master_port $((RANDOM % 30000 + 20000)) \
    train_dist_mod.py --num_decoder_layers 6 \
    --use_color \
    --weight_decay 0.0005 \
    --data_root data/3eed \
    --split_dir data/3eed/splits \
    --val_freq 10 --batch_size 16 --save_freq 10 --print_freq 100 \
    --max_epoch 100 \
    --lr_backbone=1e-3 --lr=1e-4 --lr_semantic=1e-4 \
    --dataset quad drone waymo --test_dataset quad drone waymo \
    --detect_intermediate --joint_det \
    --lr_decay_epochs 25 26 \
    --use_soft_token_loss --use_contrastive_align \
    --log_dir "$LOG_DIR" \
    --self_attend \
    --use_dual_branch \
    --use_dino_teacher \
    --dino_model "$DINOV3_MODEL" \
    --dino_layers 12 \
    --dino_sampling bilinear \
    --dino_weight "$DINO_WEIGHT" \
    --pretrained_3eed_ckpt checkpoint/final_6384/ckpt_6384.pth
