import pandas as pd
import numpy as np
import os

def add_vol12_to_usdeur():
    print("--- Calculating High-Resolution VOL_12 for USDEUR ---")
    
    # 1. Load the original Daily Data for highest precision
    try:
        daily_df = pd.read_csv('datasets/usdeur_d_2000.csv', index_col='Date', parse_dates=True)
    except FileNotFoundError:
        try:
            daily_df = pd.read_csv('datasets/usdeur_d.csv', index_col='Date', parse_dates=True)
        except FileNotFoundError:
            print("Warning: No daily data found. Trying output/USDEUR.csv")
            daily_df = pd.read_csv('output/USDEUR.csv', index_col='Date', parse_dates=True)
            
    daily_df = daily_df.sort_index()
    
    # Identify close column
    close_col = 'Close'
    for col in daily_df.columns:
        if 'Close' in col or 'USDEUR' in col:
            close_col = col
            break
            
    # Calculate Daily Returns
    daily_df['Daily_Return'] = daily_df[close_col].pct_change()
    
    # Calculate 12-Week (Approx 60 Trading Days) Rolling Volatility (Annualized)
    daily_df['USDEUR_VOL_12'] = daily_df['Daily_Return'].rolling(window=60).std() * np.sqrt(252) * 100.0
    
    # Drop rows with NaN in Volatility to save memory
    vol_series = daily_df[['USDEUR_VOL_12']].dropna()
    
    # 2. Target Master Output files
    target_files = [
        'output/USDEUR.csv',
        'docs/USDEUR_M2000.csv'
    ]
    
    for output_path in target_files:
        if not os.path.exists(output_path):
            print(f"Skipping {output_path} (not found)")
            continue
            
        print(f"Updating {output_path}...")
        master_df = pd.read_csv(output_path, index_col='Date', parse_dates=True)
        
        # Drop existing VOL_12 column if present before joining
        if 'USDEUR_VOL_12' in master_df.columns:
            master_df = master_df.drop(columns=['USDEUR_VOL_12'])
        
        # Merge the exact VOL_12 value for the matching dates in the master file
        merged_df = master_df.join(vol_series, how='left')
        
        # Forward-fill any slight missing dates
        merged_df['USDEUR_VOL_12'] = merged_df['USDEUR_VOL_12'].ffill()
        
        # Save back to output
        merged_df.to_csv(output_path)
        print(f"  -> Successfully added High-Resolution 'USDEUR_VOL_12' to {output_path}")

if __name__ == '__main__':
    add_vol12_to_usdeur()
