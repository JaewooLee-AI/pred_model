import pandas as pd
import numpy as np
import os

def add_vol12_to_sp500_masters():
    print("--- Copying VOL_12_Close and VOL_12_Open to SP500 Master Files ---")
    
    # 1. Load the primary daily source that already has the new VOL columns
    daily_file = 'datasets/^spx_d_1980.csv'
    if not os.path.exists(daily_file):
        daily_file = 'datasets/^spx_d.csv'
        
    print(f"Reading VOL columns from {daily_file}...")
    daily_df = pd.read_csv(daily_file, index_col='Date', parse_dates=True)
    daily_df = daily_df.sort_index()
    
    if 'VOL_12_Close' not in daily_df.columns or 'VOL_12_Open' not in daily_df.columns:
        print("Error: VOL_12_Close or VOL_12_Open not found in daily file. Run prep_daily_volatility.py first.")
        return
        
    vol_series = daily_df[['VOL_12_Close', 'VOL_12_Open']]
    
    # Files to update
    target_files = [
        'output/SP500.csv',
        'docs/SP500_M1980.csv',
        'docs/SP500_M2000.csv'
    ]
    
    for file_path in target_files:
        if not os.path.exists(file_path):
            print(f"Skipping {file_path} (not found)")
            continue
            
        print(f"Updating {file_path}...")
        df = pd.read_csv(file_path, index_col='Date', parse_dates=True)
        
        # Drop existing columns to prevent ValueError (overlap)
        cols_to_drop = [c for c in ['VOL_12_Close', 'VOL_12_Open', 'SP500_VOL_12'] if c in df.columns]
        if cols_to_drop:
            df = df.drop(columns=cols_to_drop)
            
        # Left join to preserve the weekly timeline
        merged_df = df.join(vol_series, how='left')
        
        # Forward fill
        merged_df['VOL_12_Close'] = merged_df['VOL_12_Close'].ffill()
        merged_df['VOL_12_Open'] = merged_df['VOL_12_Open'].ffill()
        
        merged_df.to_csv(file_path)
        print(f"  -> Success: {file_path}")

if __name__ == '__main__':
    add_vol12_to_sp500_masters()
