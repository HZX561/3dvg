#!/bin/bash
# Train 3EED with the geometry/semantic dual-branch + frozen DINO image
# teacher, warm-started from the 3EED pretrained checkpoint.
#
# - --use_dual_branch:         insert geometry/semantic enhancement while
#                              preserving the original 288-D interface.
# - --use_dino_teacher:        enable frozen-teacher alignment; it is
#                              auto-skipped per-sample on datasets whose
#                              projection cannot be verified. This script
#                              remains Quad/Drone-only for controlled training;
#                              use train_waymo_dino.sh for Waymo.
# - --pretrained_3eed_ckpt:    warm-start all original 3EED weights from the
#                              released checkpoint (strict=False), so only the
#                              new dual-branch modules are trained from scratch.
# - --dino_weight:             weight of the cosine feature-alignment loss.
#
# Override PYTHON/CUDA_VISIBLE_DEVICES when needed. Defaults to the project's
# conda environment and physical GPU 7.

PY=${PYTHON:-/home/kangshuhao/miniconda3/envs/3eed/bin/python}

CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-7} \
TORCH_DISTRIBUTED_DEBUG=INFO \
"$PY" -m torch.distributed.launch --nproc_per_node 1 --master_port $((RANDOM % 30000 + 20000)) \
    train_dist_mod.py --num_decoder_layers 6 \
    --use_color \
    --weight_decay 0.0005 \
    --data_root data/3eed \
    --split_dir data/3eed/splits \
    --val_freq 10 --batch_size 24 --save_freq 100 --print_freq 1000 \
    --max_epoch 100 \
    --lr_backbone=1e-3 --lr=1e-4 \
    --dataset quad drone --test_dataset quad drone \
    --detect_intermediate --joint_det \
    --lr_decay_epochs 25 26 \
    --use_soft_token_loss --use_contrastive_align \
    --log_dir logs \
    --self_attend \
    --use_dual_branch \
    --use_dino_teacher \
    --dino_weight 1.0 \
    --pretrained_3eed_ckpt checkpoints/final_6384/ckpt_6384.pth
