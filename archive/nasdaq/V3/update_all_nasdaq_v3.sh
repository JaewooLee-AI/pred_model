#!/bin/bash

# Exit immediately if a command exits with a non-zero status
set -e

echo "====================================="
echo " NASDAQ V3 Prediction Pipeline Start "
echo "====================================="

echo "[1/4] Running Feature Engineering..."
conda run -n torch_m4 python 1_nasdaq_v3_features.py

echo "[2/4] Running HMM Labeling..."
conda run -n torch_m4 python 2_nasdaq_v3_labeling.py

echo "[3/4] Running Walk-Forward XGBoost & SHAP Pruning..."
conda run -n torch_m4 python 3_nasdaq_v3_xgboost_shap.py

echo "[4/4] Running Inference & Dashboard Prep..."
conda run -n torch_m4 python 4_nasdaq_v3_inference.py

echo "====================================="
echo " Pipeline Complete!"
echo " Results: outputs/nasdaq_v3_final_inference.csv"
echo " Chart: outputs/NASDAQ_V3_Prediction_Chart.png"
echo "====================================="
