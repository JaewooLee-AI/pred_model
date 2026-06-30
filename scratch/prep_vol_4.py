import pandas as pd
import numpy as np
import os

def add_vol4_to_file(filepath):
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return
        
    print(f"Processing {filepath}...")
    df = pd.read_csv(filepath, index_col='Date', parse_dates=True)
    df = df.sort_index()
    
    if 'Close' not in df.columns or 'Open' not in df.columns:
        print(f"Skipping {filepath} - no Open/Close")
        return
        
    # Calculate daily returns
    close_returns = df['Close'].pct_change()
    open_returns = df['Open'].pct_change()
    
    # Calculate 20-day (4 weeks) annualized volatility
    df['VOL_4_Close'] = close_returns.rolling(window=20).std() * np.sqrt(252) * 100.0
    df['VOL_4_Open'] = open_returns.rolling(window=20).std() * np.sqrt(252) * 100.0
    
    # Fill NaNs
    df['VOL_4_Close'] = df['VOL_4_Close'].bfill().ffill()
    df['VOL_4_Open'] = df['VOL_4_Open'].bfill().ffill()
    
    df.to_csv(filepath)
    print(f"Successfully added VOL_4_Close/Open to {filepath}")

if __name__ == '__main__':
    files = [
        'datasets/^spx_d_1980.csv',
        'datasets/^spx_d_2000.csv',
        'datasets/^spx_d.csv'
    ]
    for f in files:
        add_vol4_to_file(f)
