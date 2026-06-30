#!/bin/bash

set -e

echo "================================================="
echo " NDQ V6 (Hybrid + Meta-Labeling) Pipeline  "
echo "================================================="

echo "[1/6] Running Backcasting (Imputation)..."
conda run -n torch_m4 python 1_ndq_v6_backcasting.py

echo "[2/6] Running Feature Engineering..."
conda run -n torch_m4 python 2_ndq_v6_features.py

echo "[3/6] Running Triple-Barrier Labeling..."
conda run -n torch_m4 python 3_ndq_v6_triple_barrier.py

echo "[4/6] Running Primary Model (Hybrid Trend-Residual)..."
conda run -n torch_m4 python 4_ndq_v6_primary_model.py

echo "[5/6] Running Secondary Meta-Model (RandomForest)..."
conda run -n torch_m4 python 5_ndq_v6_meta_model.py

echo "[6/6] Generating Dashboard Notebook..."
conda run -n torch_m4 python generate_ndq_v6_notebook.py

echo "================================================="
echo " Pipeline Complete!"
echo " Results: outputs/ndq_v6_final_inference.csv"
echo " Dashboard: NASDAQ_V6_Dashboard.ipynb"
echo "================================================="
