import os
import numpy as np
import pandas as pd
import yfinance as yf

RAW_DIR = '/Users/jwlee/project/pred_model/data/raw'
ticker = 'DX-Y.NYB'
base_path = os.path.join(RAW_DIR, 'dx_d.csv')

print(f"Downloading complete DX history from yfinance (Ticker: {ticker})...")
df = yf.download(ticker, start='1970-01-01')

if df.empty:
    print("Error: No data downloaded from yfinance.")
    exit(1)

if isinstance(df.columns, pd.MultiIndex):
    df.columns = df.columns.get_level_values(0)

df = df[['Open', 'High', 'Low', 'Close', 'Volume']]
df.index.name = 'Date'
df.index = df.index.tz_localize(None) # Strip timezone

print(f"Calculating volatilities for DX...")
close_returns = df['Close'].astype(float).pct_change()
open_returns = df['Open'].astype(float).pct_change()

df['VOL_4_Close'] = close_returns.rolling(window=20).std() * np.sqrt(252) * 100.0
df['VOL_4_Open'] = open_returns.rolling(window=20).std() * np.sqrt(252) * 100.0

df['VOL_12_Close'] = close_returns.rolling(window=60).std() * np.sqrt(252) * 100.0
df['VOL_12_Open'] = open_returns.rolling(window=60).std() * np.sqrt(252) * 100.0

df['VOL_4_Close'] = df['VOL_4_Close'].bfill().ffill()
df['VOL_4_Open'] = df['VOL_4_Open'].bfill().ffill()
df['VOL_12_Close'] = df['VOL_12_Close'].bfill().ffill()
df['VOL_12_Open'] = df['VOL_12_Open'].bfill().ffill()

# Save base daily file
df.to_csv(base_path)
print(f"Saved base DX file: {base_path} (Total rows: {len(df)})")

# Save M1980 slice
slice_1980 = df[df.index >= '1980-01-01']
slice_1980_path = os.path.join(RAW_DIR, 'dx_d_1980.csv')
slice_1980.to_csv(slice_1980_path)
print(f"Updated 1980 slice: {slice_1980_path} (Rows: {len(slice_1980)})")

# Save M2000 slice
slice_2000 = df[df.index >= '2000-01-01']
slice_2000_path = os.path.join(RAW_DIR, 'dx_d_2000.csv')
slice_2000.to_csv(slice_2000_path)
print(f"Updated 2000 slice: {slice_2000_path} (Rows: {len(slice_2000)})")

print("DX recreated successfully from yfinance!")
