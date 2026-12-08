#!/bin/bash
DATA=./datasets
CKPT=$1
DATASET=${2:-MM}

for MODE in 1 2 3; do
    python test_2d.py --ckpt $CKPT --dataset-name $DATASET --dataset-path $DATA --click-mode $MODE --gpus 0
done

python test_propagation.py --ckpt $CKPT --dataset-data-dir $DATA/$DATASET/Data --data-name $DATASET \
    --all-organs --init-mode 3 --init-iter-num 1 --gpus 0 --ignore-empty-gt
