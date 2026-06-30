#!/bin/bash
set -e

echo "======================================"
echo "🚀 Starting NASDAQ V2 Pipeline..."
echo "======================================"

echo "[1/5] Running Initial Baseline & Dynamic Labeling..."
python generate_initial_v2.py

echo "[2/5] Running Dynamic Fractional Diff & Features..."
python 1_nasdaq_v2_features.py

echo "[3/5] Running SHAP Pruning..."
python 2_nasdaq_v2_shap_pruning.py

echo "[4/5] Running Two-Track Meta Ensemble & HMM..."
python 3_nasdaq_v2_meta_ensemble.py
python 4_nasdaq_v2_hmm.py

echo "[5/5] Running Super Ensemble & Downside Fallback..."
python 5_nasdaq_v2_super_ensemble.py

echo "Generating Interactive Notebook..."
python generate_nasdaq_notebook.py

echo "======================================"
echo "🎉 NASDAQ V2 Pipeline Completed Successfully!"
echo "======================================"
