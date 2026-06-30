#!/bin/bash
# ==============================================================================
# KOSPI DTW Feature Generation Master Pipeline
# ==============================================================================

# 1. KOSPI_M1980_F6
echo "======================================================"
echo "[1/3] Generating KOSPI_M1980_F6..."
echo "======================================================"
conda run -n torch_m4 python generate_dtw_features.py \
    --target_col KOSPI_M1980_F6 \
    --raw_file "../../V3/datasets/^kospi_d_1980.csv" \
    --master_csv "../../V3/models/KOSPI_rebuilt_50rep.csv"

# 2. KOSPI_M2000_F6
echo "======================================================"
echo "[2/3] Generating KOSPI_M2000_F6..."
echo "======================================================"
conda run -n torch_m4 python generate_dtw_features.py \
    --target_col KOSPI_M2000_F6 \
    --raw_file "../../V3/datasets/^kospi_d_2000.csv" \
    --master_csv "../../V3/models/KOSPI_rebuilt_50rep.csv"

# 3. KOSPI_M1980_VOL4_F6
echo "======================================================"
echo "[3/3] Generating KOSPI_M1980_VOL4_F6..."
echo "======================================================"
conda run -n torch_m4 python generate_dtw_features.py \
    --target_col KOSPI_M1980_VOL4_F6 \
    --raw_file "../../V3/datasets/^kospi_d_1980.csv" \
    --master_csv "../../V3/models/KOSPI_rebuilt_50rep.csv"

echo "======================================================"
echo "All KOSPI DTW features generated successfully."
echo "======================================================"
