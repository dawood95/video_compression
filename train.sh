#!/usr/bin/env bash

python3 -B -u main.py \
	--data-root ~/Datasets/DAVIS \
	--train-file ~/Datasets/DAVIS/ImageSets/2017/train.txt \
	--val-file ~/Datasets/DAVIS/ImageSets/2017/val.txt \
	--log-root ~/Experiments/ \
	--image-size 480 \
	--num-workers 8 \
	--lr 5e-3 \
	--lr-patience 150 \
	--epoch 1000 \
	--cuda \
	--batch-size 4 \
	--seq-len 6 \
	--track \
