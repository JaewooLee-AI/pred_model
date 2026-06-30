#!/bin/bash

set -e

echo "================================================="
echo " SP500 V11 (Hybrid + Meta-Labeling) Pipeline  "
echo "================================================="

echo "[1/6] Running Backcasting (Imputation)..."
conda run -n torch_m4 python 1_sp500_v11_backcasting.py

echo "[2/6] Running Feature Engineering..."
conda run -n torch_m4 python 2_sp500_v11_features.py

echo "[3/6] Running Triple-Barrier Labeling..."
conda run -n torch_m4 python 3_sp500_v11_triple_barrier.py

echo "[4/6] Running Primary Model (Hybrid Trend-Residual)..."
conda run -n torch_m4 python 4_sp500_v11_primary_model.py

echo "[5/6] Running Secondary Meta-Model (RandomForest)..."
conda run -n torch_m4 python 5_sp500_v11_meta_model.py

echo "[6/6] Generating Dashboard Notebook..."
conda run -n torch_m4 python generate_sp500_v11_notebook.py

echo "================================================="
echo " Pipeline Complete!"
echo " Results: outputs/sp500_v11_final_inference.csv"
echo " Dashboard: SP500_V11_Dashboard.ipynb"
echo "================================================="
