#!/bin/bash

set -e

echo "================================================="
echo " 10YUSB V10 (Hybrid + Meta-Labeling) Pipeline  "
echo "================================================="

echo "[1/6] Running Backcasting (Imputation)..."
conda run -n torch_m4 python 1_10yusb_v1_backcasting.py

echo "[2/6] Running Feature Engineering..."
conda run -n torch_m4 python 2_10yusb_v1_features.py

echo "[3/6] Running Triple-Barrier Labeling..."
conda run -n torch_m4 python 3_10yusb_v1_triple_barrier.py

echo "[4/6] Running Primary Model (Hybrid Trend-Residual)..."
conda run -n torch_m4 python 4_10yusb_v1_primary_model.py

echo "[5/6] Running Secondary Meta-Model (RandomForest)..."
conda run -n torch_m4 python 5_10yusb_v1_meta_model.py

echo "[6/6] Generating Dashboard Notebook..."
conda run -n torch_m4 python generate_10yusb_v1_notebook.py

echo "================================================="
echo " Pipeline Complete!"
echo " Results: outputs/10yusb_v1_final_inference.csv"
echo " Dashboard: 10YUSB_V1_Dashboard.ipynb"
echo "================================================="
