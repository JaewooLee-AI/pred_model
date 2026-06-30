import pandas as pd
import numpy as np

def add_vol12_to_kospi():
    print("--- Calculating High-Resolution VOL_12 for KOSPI ---")
    
    # 1. Load the original Daily Data for highest precision
    try:
        daily_df = pd.read_csv('datasets/^kospi_d_1980.csv', index_col='Date', parse_dates=True)
    except FileNotFoundError:
        print("Fallback to ^kospi_d.csv")
        daily_df = pd.read_csv('datasets/^kospi_d.csv', index_col='Date', parse_dates=True)
        
    daily_df = daily_df.sort_index()
    
    # Check close column name
    close_col = 'Close'
    if 'Close' not in daily_df.columns and 'KOSPI_Close' in daily_df.columns:
        close_col = 'KOSPI_Close'
    
    # Calculate Daily Returns
    daily_df['Daily_Return'] = daily_df[close_col].pct_change()
    
    # Calculate 12-Week (Approx 60 Trading Days) Rolling Volatility (Annualized)
    daily_df['KOSPI_VOL_12'] = daily_df['Daily_Return'].rolling(window=60).std() * np.sqrt(252) * 100.0
    
    # Drop rows with NaN in Volatility to save memory
    vol_series = daily_df[['KOSPI_VOL_12']].dropna()
    
    # 2. Load the target Master Output file
    output_path = 'output/KOSPI.csv'
    master_df = pd.read_csv(output_path, index_col='Date', parse_dates=True)
    
    # Merge the exact VOL_12 value for the matching dates in the master file
    merged_df = master_df.join(vol_series, how='left')
    
    # Forward-fill any slight missing dates
    merged_df['KOSPI_VOL_12'] = merged_df['KOSPI_VOL_12'].ffill()
    
    # Save back to output
    merged_df.to_csv(output_path)
    
    print(f"Successfully added 'KOSPI_VOL_12' to {output_path}")
    print("\nSample Data (Recent 5 rows):")
    cols_to_show = ['KOSPI_Close', 'KOSPI_M1980_F6', 'KOSPI_VOL_12']
    valid_cols = [c for c in cols_to_show if c in merged_df.columns]
    print(merged_df[valid_cols].tail())
    
if __name__ == '__main__':
    add_vol12_to_kospi()
