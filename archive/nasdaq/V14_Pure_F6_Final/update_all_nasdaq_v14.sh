#!/bin/bash

set -e

echo "================================================="
echo " NASDAQ V14 (Hybrid + Meta-Labeling) Pipeline  "
echo "================================================="

echo "[1/6] Running Backcasting (Imputation)..."
conda run -n torch_m4 python 1_nasdaq_v14_backcasting.py

echo "[2/6] Running Feature Engineering..."
conda run -n torch_m4 python 2_nasdaq_v14_features.py

echo "[3/6] Running Triple-Barrier Labeling..."
conda run -n torch_m4 python 3_nasdaq_v14_triple_barrier.py

echo "[4/6] Running Primary Model (Hybrid Trend-Residual)..."
conda run -n torch_m4 python 4_nasdaq_v14_primary_model.py

echo "[5/6] Running Secondary Meta-Model (RandomForest)..."
conda run -n torch_m4 python 5_nasdaq_v14_meta_model.py

echo "[6/6] Generating Dashboard Notebook..."
conda run -n torch_m4 python generate_nasdaq_v14_notebook.py

echo "================================================="
echo " Pipeline Complete!"
echo " Results: outputs/nasdaq_v14_final_inference.csv"
echo " Dashboard: NASDAQ_V14_Dashboard.ipynb"
echo "================================================="
