#!/bin/bash
# ==============================================================================
# NASDAQ DTW Feature Generation Master Pipeline
# ==============================================================================

# Initialize the rebuilt CSV if it doesn't exist
if [ ! -f "../models/NASDAQ_rebuilt_dtw.csv" ]; then
    echo "Initializing NASDAQ_rebuilt_dtw.csv from NASDAQ.csv..."
    cp "../models/NASDAQ.csv" "../models/NASDAQ_rebuilt_dtw.csv"
fi

# 1. NASDAQ_M1980_F6
echo "======================================================"
echo "[1/3] Generating NASDAQ_M1980_F6..."
echo "======================================================"
conda run -n torch_m4 python generate_dtw_features.py \
    --target_col NASDAQ_M1980_F6 \
    --raw_file "../datasets/^ndq_d_1980.csv" \
    --master_csv "../models/NASDAQ_rebuilt_dtw.csv"

# 2. NASDAQ_M2000_F6
echo "======================================================"
echo "[2/3] Generating NASDAQ_M2000_F6..."
echo "======================================================"
conda run -n torch_m4 python generate_dtw_features.py \
    --target_col NASDAQ_M2000_F6 \
    --raw_file "../datasets/^ndq_d_2000.csv" \
    --master_csv "../models/NASDAQ_rebuilt_dtw.csv"

# 3. NASDAQ_M1980_VOL4_F6
echo "======================================================"
echo "[3/3] Generating NASDAQ_M1980_VOL4_F6..."
echo "======================================================"
conda run -n torch_m4 python generate_dtw_features.py \
    --target_col NASDAQ_M1980_VOL4_F6 \
    --raw_file "../datasets/^ndq_d_1980.csv" \
    --master_csv "../models/NASDAQ_rebuilt_dtw.csv"

echo "======================================================"
echo "All NASDAQ DTW features generated successfully."
echo "======================================================"
