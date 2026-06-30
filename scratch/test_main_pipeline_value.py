import os
import sys

# We add root dir to path so we can import main_pipeline
sys.path.append(os.getcwd())
import main_pipeline
import torch

# Force CPU
main_pipeline.DEVICE = torch.device("cpu")

args = ("2026-02-13", "data/raw/^spx_d_1980.csv", False, 24)
print("Running run_one_lstm_date from main_pipeline on CPU:")
date_str, score = main_pipeline.run_one_lstm_date(args)
print(f"Returned score: {score}%")
