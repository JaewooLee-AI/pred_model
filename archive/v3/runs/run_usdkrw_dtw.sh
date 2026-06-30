#!/bin/bash
# ==============================================================================
# USDKRW DTW Feature Generation Master Pipeline
# ==============================================================================

# Initialize the rebuilt CSV if it doesn't exist
if [ ! -f "../models/USDKRW_rebuilt_50rep.csv" ]; then
    echo "Initializing USDKRW_rebuilt_50rep.csv from USDKRW.csv..."
    cp "../models/USDKRW.csv" "../models/USDKRW_rebuilt_50rep.csv"
fi

# 1. USDKRW_M1980_F6
echo "======================================================"
echo "[1/3] Generating USDKRW_M1980_F6..."
echo "======================================================"
conda run -n torch_m4 python generate_dtw_features.py \
    --target_col USDKRW_M1980_F6 \
    --raw_file "../datasets/usdkrw_d_1980.csv" \
    --master_csv "../models/USDKRW_rebuilt_50rep.csv"

# 2. USDKRW_M2000_F6
echo "======================================================"
echo "[2/3] Generating USDKRW_M2000_F6..."
echo "======================================================"
conda run -n torch_m4 python generate_dtw_features.py \
    --target_col USDKRW_M2000_F6 \
    --raw_file "../datasets/usdkrw_d_2000.csv" \
    --master_csv "../models/USDKRW_rebuilt_50rep.csv"

# 3. USDKRW_M1980_VOL4_F6
echo "======================================================"
echo "[3/3] Generating USDKRW_M1980_VOL4_F6..."
echo "======================================================"
conda run -n torch_m4 python generate_dtw_features.py \
    --target_col USDKRW_M1980_VOL4_F6 \
    --raw_file "../datasets/usdkrw_d_1980.csv" \
    --master_csv "../models/USDKRW_rebuilt_50rep.csv"

echo "======================================================"
echo "All USDKRW DTW features generated successfully."
echo "======================================================"
