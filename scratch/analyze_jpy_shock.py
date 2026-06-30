import pandas as pd
import numpy as np

# Load CSV files
kospi = pd.read_csv("scratch/kospi_gpu_forecast.csv")[["Date", "V16_Predicted_Close"]].rename(columns={"V16_Predicted_Close": "KOSPI"})
nasdaq = pd.read_csv("scratch/nasdaq_gpu_forecast.csv")[["Date", "V16_Predicted_Close"]].rename(columns={"V16_Predicted_Close": "NASDAQ"})
sp500 = pd.read_csv("scratch/future_forecast_comparison.csv")[["Date", "GPU_Pred_Close"]].rename(columns={"GPU_Pred_Close": "SP500"})
usdjpy = pd.read_csv("scratch/usdjpy_gpu_forecast.csv")[["Date", "V16_Predicted_Close"]].rename(columns={"V16_Predicted_Close": "USDJPY"})
usdkrw = pd.read_csv("scratch/usdkrw_gpu_forecast.csv")[["Date", "V16_Predicted_Close"]].rename(columns={"V16_Predicted_Close": "USDKRW"})
dx = pd.read_csv("scratch/dx_gpu_forecast.csv")[["Date", "V16_Predicted_Close"]].rename(columns={"V16_Predicted_Close": "DX"})

# Merge all datasets
df = kospi.merge(nasdaq, on="Date")
df = df.merge(sp500, on="Date")
df = df.merge(usdjpy, on="Date")
df = df.merge(usdkrw, on="Date")
df = df.merge(dx, on="Date")

# Sort by date
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").reset_index(drop=True)

# Calculate percent changes
for col in ["KOSPI", "NASDAQ", "SP500", "USDJPY", "USDKRW", "DX"]:
    df[f"{col}_pct"] = df[col].pct_change() * 100

# Select shock period (September to November 2026)
shock_df = df[(df["Date"] >= "2026-09-01") & (df["Date"] <= "2026-11-30")].copy()

# Lead-Lag Analysis: Correlation between USDJPY(t) and Asset(t + lag)
# Positive lag: USDJPY leads Asset (USDJPY at t, Asset at t+lag)
# Negative lag: Asset leads USDJPY (USDJPY at t, Asset at t-lag => Asset leads)
print("### CORRECTED LEAD-LAG ANALYSIS: USDJPY vs Equities (Correlation of USDJPY(t) with Asset(t + lag))")
lags = [-3, -2, -1, 0, 1, 2, 3]
lead_lag_results = []
for lag in lags:
    row = {"Lag (weeks)": lag}
    for asset in ["KOSPI", "NASDAQ", "SP500"]:
        # Correlation of USDJPY(t) with Asset(t + lag)
        # Shift the asset by -lag so that index t contains Asset(t + lag)
        corr = shock_df["USDJPY"].corr(shock_df[asset].shift(-lag))
        row[asset] = corr
    lead_lag_results.append(row)
print(pd.DataFrame(lead_lag_results).to_markdown(index=False))
