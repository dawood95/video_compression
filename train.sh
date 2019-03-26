#!/usr/bin/env bash

python3 -B -u main.py \
	--data-root ~/Datasets/DAVIS \
	--train-file ~/Datasets/DAVIS/ImageSets/2017/train.txt \
	--val-file ~/Datasets/DAVIS/ImageSets/2017/val.txt \
	--log-root ~/Experiments/ \
	--image-size 256 \
	--num-workers 8 \
	--lr 1e-3 \
	--lr-patience 100 \
	--epoch 500 \
	--cuda \
	--batch-size 8 \
	--seq-len 5 \
	--track \
