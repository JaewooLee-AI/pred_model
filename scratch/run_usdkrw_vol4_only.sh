#!/bin/bash
# USDKRW Background Tasks Runner (VOL4 Only)
echo "1. Starting USDKRW VOL4 M1980 F6..."
source venv/bin/activate
python scratch/fast_VOL_4_usdkrw.py 1980 6

echo "2. Starting USDKRW VOL4 M2000 F6..."
python scratch/fast_VOL_4_usdkrw.py 2000 6

echo "ALL USDKRW VOL4 GENERATION TASKS COMPLETED."
