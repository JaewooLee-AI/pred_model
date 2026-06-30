import pandas as pd
import numpy as np
import os

def fix_sp500_vol_columns():
    print("--- Fixing SP500 VOL Columns (Rename & Clear Future) ---")
    
    target_files = [
        'output/SP500.csv',
        'docs/SP500_M1980.csv',
        'docs/SP500_M2000.csv'
    ]
    
    for file_path in target_files:
        if not os.path.exists(file_path):
            print(f"Skipping {file_path} (not found)")
            continue
            
        print(f"Processing {file_path}...")
        df = pd.read_csv(file_path, index_col='Date', parse_dates=True)
        
        # 1. Rename Columns
        rename_map = {}
        if 'VOL_12_Close' in df.columns:
            rename_map['VOL_12_Close'] = 'SP500_VOL_12_Close'
        if 'VOL_12_Open' in df.columns:
            rename_map['VOL_12_Open'] = 'SP500_VOL_12_Open'
            
        if rename_map:
            df = df.rename(columns=rename_map)
            print(f"  -> Renamed columns: {rename_map}")
            
        # 2. Clear Future Values (Where Close is NaN)
        # If the actual market 'Close' price is missing (future dates), 
        # the volatility shouldn't be forward-filled. It must be NaN.
        close_col = 'Close'
        if close_col not in df.columns and 'SP500_Close' in df.columns:
            close_col = 'SP500_Close'
            
        if close_col in df.columns and 'SP500_VOL_12_Close' in df.columns:
            # Find future rows where Close is NaN
            future_mask = df[close_col].isna()
            
            # Count how many we are clearing
            clear_count = future_mask.sum()
            
            # Set VOLs to NaN for those future rows
            df.loc[future_mask, 'SP500_VOL_12_Close'] = np.nan
            if 'SP500_VOL_12_Open' in df.columns:
                df.loc[future_mask, 'SP500_VOL_12_Open'] = np.nan
                
            print(f"  -> Cleared VOL data for {clear_count} future weeks.")
            
        # Save back
        df.to_csv(file_path)
        print(f"  -> Saved {file_path}")
        
    # Also quickly fix the daily source files just in case
    daily_files = ['datasets/^spx_d_1980.csv', 'datasets/^spx_d_2000.csv', 'datasets/^spx_d.csv']
    for d_file in daily_files:
        if os.path.exists(d_file):
            df = pd.read_csv(d_file, index_col='Date', parse_dates=True)
            rename_map = {}
            if 'VOL_12_Close' in df.columns: rename_map['VOL_12_Close'] = 'SP500_VOL_12_Close'
            if 'VOL_12_Open' in df.columns: rename_map['VOL_12_Open'] = 'SP500_VOL_12_Open'
            if rename_map:
                df = df.rename(columns=rename_map)
                df.to_csv(d_file)
                print(f"  -> Renamed daily source {d_file}")

if __name__ == '__main__':
    fix_sp500_vol_columns()
