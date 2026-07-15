#!/bin/bash
# Train the dual branch with frozen-DINO alignment on the verified Waymo
# camera projection. The model is warm-started from the released 3EED weights.

PY=${PYTHON:-/home/kangshuhao/miniconda3/envs/3eed/bin/python}

TORCH_DISTRIBUTED_DEBUG=INFO CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} \
"$PY" -m torch.distributed.launch --nproc_per_node 1 --master_port $((RANDOM % 30000 + 20000)) \
    train_dist_mod.py --num_decoder_layers 6 \
    --use_color \
    --weight_decay 0.0005 \
    --data_root data/3eed \
    --split_dir data/3eed/splits \
    --val_freq 5 --batch_size 16 --save_freq 10 --print_freq 500 \
    --max_epoch 100 \
    --lr_backbone=1e-3 --lr=1e-4 \
    --dataset waymo --test_dataset waymo \
    --detect_intermediate --joint_det \
    --lr_decay_epochs 25 26 \
    --use_soft_token_loss --use_contrastive_align \
    --log_dir logs \
    --self_attend \
    --use_dual_branch \
    --use_dino_teacher \
    --dino_weight 1.0 \
    --pretrained_3eed_ckpt checkpoints/final_6384/ckpt_6384.pth
