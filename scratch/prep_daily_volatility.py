import pandas as pd
import numpy as np
import os
import sys

def add_volatility_to_daily_file(filepath):
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return False
        
    print(f"Processing {filepath}...")
    df = pd.read_csv(filepath, index_col='Date', parse_dates=True)
    df = df.sort_index()
    
    # Check if necessary columns exist
    if 'Close' not in df.columns or 'Open' not in df.columns:
        print(f"  -> Missing 'Open' or 'Close' in {filepath}. Skipping.")
        return False
        
    # Calculate daily returns
    close_returns = df['Close'].pct_change()
    open_returns = df['Open'].pct_change()
    
    # Calculate 60-day (12 weeks) annualized volatility
    # Use bfill to handle the first 60 days of NaN so the entire history remains intact
    df['VOL_12_Close'] = close_returns.rolling(window=60).std() * np.sqrt(252) * 100.0
    df['VOL_12_Open'] = open_returns.rolling(window=60).std() * np.sqrt(252) * 100.0
    
    # Backward fill the initial 60 days where rolling std is NaN, then forward fill any other gaps
    df['VOL_12_Close'] = df['VOL_12_Close'].bfill().ffill()
    df['VOL_12_Open'] = df['VOL_12_Open'].bfill().ffill()
    
    # Overwrite the original file
    df.to_csv(filepath)
    print(f"  -> Successfully updated {filepath} with VOL_12_Close and VOL_12_Open")
    return True

def main():
    if len(sys.argv) < 2:
        print("Usage: python prep_daily_volatility.py <asset_prefix> (e.g. ^spx)")
        sys.exit(1)
        
    asset_prefix = sys.argv[1]
    
    file_1980 = f"datasets/{asset_prefix}_d_1980.csv"
    file_2000 = f"datasets/{asset_prefix}_d_2000.csv"
    file_base = f"datasets/{asset_prefix}_d.csv"
    
    processed_any = False
    if add_volatility_to_daily_file(file_1980): processed_any = True
    if add_volatility_to_daily_file(file_2000): processed_any = True
    if add_volatility_to_daily_file(file_base): processed_any = True
    
    if not processed_any:
        print(f"Warning: No daily files found for prefix '{asset_prefix}' in datasets/")

if __name__ == '__main__':
    main()
