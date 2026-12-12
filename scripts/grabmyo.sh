#!/bin/bash

algos=("FOTTA")
tb=32
k=1
c=0.2
arch="XceptionTime"
dataset="grabmyo"
subs=($(seq 1 43))
seeds=(1 2 3 4 5)
dev="cuda:0"

for seed in "${seeds[@]}"; do
  echo "Running seed=$seed"
  for sub in "${subs[@]}"; do
    for algo in "${algos[@]}"; do
      python main.py \
        --algo "$algo" \
        --dataset "$dataset" \
        --arch "$arch" \
        --fuzzy_par_k $k \
        --fuzzy_par_c $c \
        --test_batch $tb \
        --momentum 0.1 \
        --stride $tb \
        --subject $sub \
        --seed $seed \
        --disrupt "none" \
        --disrupt_ratio 1 \
        --imbalance_count 24 \
        --poor_batches 1 \
        --device $dev
      wait
    done
  done
done