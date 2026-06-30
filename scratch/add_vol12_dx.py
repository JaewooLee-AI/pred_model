import pandas as pd
import numpy as np

def add_vol12_to_dx():
    print("--- Calculating High-Resolution VOL_12 for DX ---")
    
    # 1. Load the original Daily Data for highest precision
    try:
        daily_df = pd.read_csv('datasets/dx_d_1980.csv', index_col='Date', parse_dates=True)
    except FileNotFoundError:
        try:
            daily_df = pd.read_csv('datasets/dx_d_2000.csv', index_col='Date', parse_dates=True)
        except FileNotFoundError:
            # Fallback
            daily_df = pd.read_csv('datasets/dx_d.csv', index_col='Date', parse_dates=True)
            
    daily_df = daily_df.sort_index()
    
    # Identify close column
    close_col = 'Close'
    for col in daily_df.columns:
        if 'Close' in col or 'DX' in col:
            close_col = col
            break
            
    # Calculate Daily Returns
    daily_df['Daily_Return'] = daily_df[close_col].pct_change()
    
    # Calculate 12-Week (Approx 60 Trading Days) Rolling Volatility (Annualized)
    daily_df['DX_VOL_12'] = daily_df['Daily_Return'].rolling(window=60).std() * np.sqrt(252) * 100.0
    
    # Drop rows with NaN in Volatility to save memory
    vol_series = daily_df[['DX_VOL_12']].dropna()
    
    # 2. Load the target Master Output file
    output_path = 'output/DX.csv'
    master_df = pd.read_csv(output_path, index_col='Date', parse_dates=True)
    
    # Drop existing VOL_12 column if present before joining
    if 'DX_VOL_12' in master_df.columns:
        master_df = master_df.drop(columns=['DX_VOL_12'])
    
    # Merge the exact VOL_12 value for the matching dates in the master file
    merged_df = master_df.join(vol_series, how='left')
    
    # Forward-fill any slight missing dates
    merged_df['DX_VOL_12'] = merged_df['DX_VOL_12'].ffill()
    
    # Save back to output
    merged_df.to_csv(output_path)
    
    print(f"Successfully added High-Resolution 'DX_VOL_12' to {output_path}")

if __name__ == '__main__':
    add_vol12_to_dx()
