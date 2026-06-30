#!/bin/bash

# Activate the correct conda environment if necessary
# source activate torch_m4

echo "Starting massive SP500 F6 Reconstruction..."

echo "[1/3] Rebuilding SP500_M1980_F6..."
conda run -n torch_m4 python /Users/jwlee/project/pred_model/scratch/generate_sp500_f6_all.py \
    --target_col SP500_M1980_F6 \
    --raw_file /Users/jwlee/project/pred_model/V3/datasets/^spx_d_1980.csv

echo "[2/3] Rebuilding SP500_M2000_F6..."
conda run -n torch_m4 python /Users/jwlee/project/pred_model/scratch/generate_sp500_f6_all.py \
    --target_col SP500_M2000_F6 \
    --raw_file /Users/jwlee/project/pred_model/V3/datasets/^spx_d_2000.csv

echo "[3/3] Rebuilding SP500_M1980_VOL4_F6..."
conda run -n torch_m4 python /Users/jwlee/project/pred_model/scratch/generate_sp500_f6_all.py \
    --target_col SP500_M1980_VOL4_F6 \
    --raw_file /Users/jwlee/project/pred_model/V3/datasets/^spx_d_1980.csv

echo "All 3 F6 reconstructions complete. Rebuilt file is saved as V3/models/SP500_rebuilt_50rep.csv"
