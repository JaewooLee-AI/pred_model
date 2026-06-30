#!/bin/bash

set -e

echo "================================================="
echo " NASDAQ V4 (Triple-Barrier) Prediction Pipeline  "
echo "================================================="

echo "[1/5] Running Feature Engineering..."
conda run -n torch_m4 python 1_nasdaq_v4_features.py

echo "[2/5] Running Triple-Barrier Labeling..."
conda run -n torch_m4 python 2_nasdaq_v4_triple_barrier.py

echo "[3/5] Running Walk-Forward XGBoost (Multi-Class) & SHAP Pruning..."
conda run -n torch_m4 python 3_nasdaq_v4_xgboost_shap.py

echo "[4/5] Running Inference & Plotting..."
conda run -n torch_m4 python 4_nasdaq_v4_inference.py

echo "[5/5] Generating Dashboard Notebook..."
conda run -n torch_m4 python generate_nasdaq_v4_notebook.py

echo "================================================="
echo " Pipeline Complete!"
echo " Results: outputs/nasdaq_v4_final_inference.csv"
echo " Chart: outputs/NASDAQ_V4_Prediction_Chart.png"
echo " Dashboard: NASDAQ_V4_Dashboard.ipynb"
echo "================================================="
