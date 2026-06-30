#!/bin/bash

set -e

echo "================================================="
echo " KOSPI V2 (Hybrid + Meta-Labeling) Pipeline  "
echo "================================================="

echo "[1/6] Running Backcasting (Imputation)..."
conda run -n torch_m4 python 1_kospi_v2_backcasting.py

echo "[2/6] Running Feature Engineering..."
conda run -n torch_m4 python 2_kospi_v2_features.py

echo "[3/6] Running Triple-Barrier Labeling..."
conda run -n torch_m4 python 3_kospi_v2_triple_barrier.py

echo "[4/6] Running Primary Model (Hybrid Trend-Residual)..."
conda run -n torch_m4 python 4_kospi_v2_primary_model.py

echo "[5/6] Running Secondary Meta-Model (RandomForest)..."
conda run -n torch_m4 python 5_kospi_v2_meta_model.py

echo "[6/6] Generating Dashboard Notebook..."
conda run -n torch_m4 python generate_kospi_v2_notebook.py

echo "================================================="
echo " Pipeline Complete!"
echo " Results: outputs/kospi_v2_final_inference.csv"
echo " Dashboard: KOSPI_V2_Dashboard.ipynb"
echo "================================================="
