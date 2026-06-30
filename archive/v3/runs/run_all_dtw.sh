#!/bin/bash
# ==============================================================================
# SP500 DTW Feature Generation Master Pipeline
# ==============================================================================
# This script sequentially triggers the generation of the 3 core DTW features.
# It automatically targets missing dates in the master SP500_rebuilt_50rep.csv file.
# ==============================================================================

# 1. SP500_M1980_F6
echo "======================================================"
echo "[1/3] Generating SP500_M1980_F6..."
echo "======================================================"
conda run -n torch_m4 python generate_dtw_features.py \
    --target_col SP500_M1980_F6 \
    --raw_file "../../V3/datasets/^spx_d_1980.csv" \
    --master_csv "../../V3/models/SP500_rebuilt_50rep.csv"

# 2. SP500_M2000_F6
echo "======================================================"
echo "[2/3] Generating SP500_M2000_F6..."
echo "======================================================"
conda run -n torch_m4 python generate_dtw_features.py \
    --target_col SP500_M2000_F6 \
    --raw_file "../../V3/datasets/^spx_d_2000.csv" \
    --master_csv "../../V3/models/SP500_rebuilt_50rep.csv"

# 3. SP500_M1980_VOL4_F6
echo "======================================================"
echo "[3/3] Generating SP500_M1980_VOL4_F6..."
echo "======================================================"
conda run -n torch_m4 python generate_dtw_features.py \
    --target_col SP500_M1980_VOL4_F6 \
    --raw_file "../../V3/datasets/^spx_d_1980.csv" \
    --master_csv "../../V3/models/SP500_rebuilt_50rep.csv"

echo "======================================================"
echo "All DTW features generated successfully."
echo "======================================================"
