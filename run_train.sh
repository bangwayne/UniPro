#!/bin/bash
DATA=./datasets

python train_stage1.py data.dataset_path=$DATA

STAGE1_CKPT=$(ls -td exp/*_stage1 | head -1)/latest_moe_model.pth
python train_stage2.py data.dataset_path=$DATA training.stage1_pretrained=$STAGE1_CKPT
