import pandas as pd
import numpy as np
import os

# Base directory for rebuilt files
base_dir = "data/rebuilt"

def load_data(file_path, close_col, name):
    df = pd.read_csv(file_path, index_col='Date', parse_dates=True).sort_index()
    return df[[close_col]].rename(columns={close_col: name})

kospi = load_data(os.path.join(base_dir, "KOSPI_M1980.csv"), "KOSPI_Close", "KOSPI")
nasdaq = load_data(os.path.join(base_dir, "NASDAQ_M1980.csv"), "NASDAQ_Close", "NASDAQ")
sp500 = load_data(os.path.join(base_dir, "SP500_M1980.csv"), "SP500_Close", "SP500")

# Load GPU forecasts
kospi_f = pd.read_csv("scratch/kospi_gpu_forecast.csv", index_col="Date", parse_dates=True).rename(columns={"V16_Predicted_Close": "KOSPI"})
nasdaq_f = pd.read_csv("scratch/nasdaq_gpu_forecast.csv", index_col="Date", parse_dates=True).rename(columns={"V16_Predicted_Close": "NASDAQ"})
sp500_f = pd.read_csv("scratch/future_forecast_comparison.csv", index_col="Date", parse_dates=True).rename(columns={"GPU_Pred_Close": "SP500"})

# --- 1. Real March 2026 Iran War Shock Drawdown ---
# We define the peak window as Feb 1 to Feb 28, and the trough window as Mar 1 to Apr 15
print("### ACTUAL 2026 SPRING DRAWDOWN (IRAN WAR SHOCK)")
for df, name in [(sp500, "SP500"), (nasdaq, "NASDAQ"), (kospi, "KOSPI")]:
    df_clean = df.dropna()
    peak_row = df_clean.loc["2026-02-01":"2026-02-28"]
    if len(peak_row) > 0:
        peak_idx = peak_row[name].idxmax()
        peak_val = peak_row[name].max()
        
        trough_row = df_clean.loc[peak_idx:"2026-04-15"]
        trough_idx = trough_row[name].idxmin()
        trough_val = trough_row[name].min()
        
        dd = (trough_val - peak_val) / peak_val * 100
        print(f"{name}: Peak on {peak_idx.strftime('%Y-%m-%d')} ({peak_val:.2f}) -> Trough on {trough_idx.strftime('%Y-%m-%d')} ({trough_val:.2f}) | Drawdown: {dd:.2f}%")

# --- 2. Projected Autumn-Winter 2026/2027 Drawdown ---
# Peak window: Jul 1 to Oct 15. Trough window: Oct 16 to Feb 15
print("\n### PROJECTED 2026 AUTUMN - 2027 WINTER DRAWDOWN")
for df_f, name in [(sp500_f, "SP500"), (nasdaq_f, "NASDAQ"), (kospi_f, "KOSPI")]:
    peak_row = df_f.loc["2026-07-01":"2026-10-15"]
    if len(peak_row) > 0:
        peak_idx = peak_row[name].idxmax()
        peak_val = peak_row[name].max()
        
        trough_row = df_f.loc[peak_idx:"2027-02-15"]
        trough_idx = trough_row[name].idxmin()
        trough_val = trough_row[name].min()
        
        dd = (trough_val - peak_val) / peak_val * 100
        print(f"{name}: Peak on {peak_idx.strftime('%Y-%m-%d')} ({peak_val:.2f}) -> Trough on {trough_idx.strftime('%Y-%m-%d')} ({trough_val:.2f}) | Drawdown: {dd:.2f}%")
