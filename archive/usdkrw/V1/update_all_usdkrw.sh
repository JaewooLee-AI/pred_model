#!/bin/bash

set -e

echo "================================================="
echo " USDKRW V1 (Dual Ensemble + Liquidity) Pipeline  "
echo "================================================="

echo "[1/6] Running Feature Engineering..."
conda run -n torch_m4 python 1_usdkrw_features.py

echo "[2/6] Running Labeling & HMM Regime Extraction..."
conda run -n torch_m4 python 2_usdkrw_labeling_hmm.py

echo "[3/6] Running Dual XGBoost Training (Global & Local)..."
conda run -n torch_m4 python 3_usdkrw_dual_xgboost.py

echo "[4/6] Running Inference (Dual Synthesis)..."
conda run -n torch_m4 python 4_usdkrw_inference.py

echo "[5/6] Generating Dashboard Notebook..."
conda run -n torch_m4 python generate_usdkrw_notebook.py

echo "[6/6] Plotting Static Chart..."
conda run -n torch_m4 python plot_chart.py

echo "================================================="
echo " Pipeline Complete!"
echo " Results: outputs/usdkrw_final_inference.csv"
echo " Dashboard: USDKRW_V1_Dashboard.ipynb"
echo "================================================="
