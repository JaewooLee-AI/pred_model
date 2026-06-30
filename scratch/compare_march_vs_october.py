import pandas as pd
import numpy as np
import os

# Base directory for rebuilt files
base_dir = "data/rebuilt"

def analyze_drawdown(file_path, close_col, name):
    df = pd.read_csv(file_path, index_col='Date', parse_dates=True).sort_index()
    return df[[close_col]].rename(columns={close_col: name})

kospi = analyze_drawdown(os.path.join(base_dir, "KOSPI_M1980.csv"), "KOSPI_Close", "KOSPI")
nasdaq = analyze_drawdown(os.path.join(base_dir, "NASDAQ_M1980.csv"), "NASDAQ_Close", "NASDAQ")
sp500 = analyze_drawdown(os.path.join(base_dir, "SP500_M1980.csv"), "SP500_Close", "SP500")

# Load GPU forecasts for October 2026 - May 2027
kospi_f = pd.read_csv("scratch/kospi_gpu_forecast.csv", index_col="Date", parse_dates=True).rename(columns={"V16_Predicted_Close": "KOSPI"})
nasdaq_f = pd.read_csv("scratch/nasdaq_gpu_forecast.csv", index_col="Date", parse_dates=True).rename(columns={"V16_Predicted_Close": "NASDAQ"})
sp500_f = pd.read_csv("scratch/future_forecast_comparison.csv", index_col="Date", parse_dates=True).rename(columns={"GPU_Pred_Close": "SP500"})

# --- 1. March 2026 Actual Drop (Iran War Shock) ---
# Filter March 2026 to May 2026 historical data
m_start, m_end = "2026-03-01", "2026-05-31"

print("### ACTUAL DRAWDOWN IN MARCH - MAY 2026 (Iran War tension)")
for df, name in [(sp500, "SP500"), (nasdaq, "NASDAQ"), (kospi, "KOSPI")]:
    hist_sub = df.loc[m_start:m_end].dropna()
    if len(hist_sub) > 0:
        peak_idx = hist_sub[name].idxmax()
        peak_val = hist_sub[name].max()
        # Find the minimum *after* the peak
        post_peak = hist_sub.loc[peak_idx:]
        trough_idx = post_peak[name].idxmin()
        trough_val = post_peak[name].min()
        dd = (trough_val - peak_val) / peak_val * 100
        print(f"{name}: Peak on {peak_idx.strftime('%Y-%m-%d')} ({peak_val:.2f}) -> Trough on {trough_idx.strftime('%Y-%m-%d')} ({trough_val:.2f}) | Drawdown: {dd:.2f}%")
    else:
        print(f"{name}: No historical data in this range.")

print("\n### PROJECTED DRAWDOWN IN OCT 2026 - JAN 2027")
f_start, f_end = "2026-07-03", "2027-02-15"
for df_f, name in [(sp500_f, "SP500"), (nasdaq_f, "NASDAQ"), (kospi_f, "KOSPI")]:
    fc_sub = df_f.loc[f_start:f_end]
    if len(fc_sub) > 0:
        # For forecast, let's find the peak in autumn (e.g. Aug-Oct) and trough in Oct-Jan
        peak_idx = fc_sub[name].idxmax()
        peak_val = fc_sub[name].max()
        # Find the minimum *after* the peak
        post_peak = fc_sub.loc[peak_idx:]
        trough_idx = post_peak[name].idxmin()
        trough_val = post_peak[name].min()
        dd = (trough_val - peak_val) / peak_val * 100
        print(f"{name}: Projected Peak on {peak_idx.strftime('%Y-%m-%d')} ({peak_val:.2f}) -> Projected Trough on {trough_idx.strftime('%Y-%m-%d')} ({trough_val:.2f}) | Drawdown: {dd:.2f}%")
    else:
        print(f"{name}: No forecast data in this range.")
