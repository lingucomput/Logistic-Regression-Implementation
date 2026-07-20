#!/bin/bash
SEEDS=(0 42 1337 2026 3407)

for seed in "${SEEDS[@]}"
do
   # Manipulasi file configuration.py menggunakan sed (Unix) secara dinamis
   sed -i '' "s/^RANDOM_SEED = .*/RANDOM_SEED = $seed/" configuration.py
   
   echo "Executing pipeline with seed: $seed"
   # python train.py
   python train.py
done