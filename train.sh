#!/usr/bin/env bash

python3 -B -u main.py \
	--data-root /media/HDD1/Datasets/DAVIS \
	--train-file /media/HDD1/Datasets/DAVIS/ImageSets/2017/train.txt \
	--val-file /media/HDD1/Datasets/DAVIS/ImageSets/2017/val.txt \
	--log-root /media/HDD2/dawood/Experiments/ \
	--image-size 320 \
	--num-workers 8 \
	--lr 1e-3 \
	--lr-patience 150 \
	--epoch 400 \
	--cuda \
	--batch-size 12 \
	--track \
	--seq-len 5 
