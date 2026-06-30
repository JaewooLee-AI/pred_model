#!/bin/bash
# KOSPI Background Tasks Runner

echo "1. Starting KOSPI VOL4 M1980 F6..."
source venv/bin/activate
python scratch/fast_VOL_4_kospi.py 1980 6

echo "2. Starting KOSPI VOL4 M2000 F6..."
python scratch/fast_VOL_4_kospi.py 2000 6

echo "3. Starting KOSPI 5% Strict Validation..."
python scratch/verify_kospi_proper.py

echo "ALL KOSPI BACKGROUND TASKS COMPLETED."
