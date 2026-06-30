#!/bin/bash
cd /Users/jwlee/project/pred_model
source venv/bin/activate

echo "Starting NASDAQ VOL_4 Generation..."
echo "Running M1980 F6..."
python scratch/fast_VOL_4_nasdaq.py 1980 6
echo "Running M2000 F6..."
python scratch/fast_VOL_4_nasdaq.py 2000 6

echo "ALL NASDAQ VOL4 GENERATION TASKS COMPLETED."
