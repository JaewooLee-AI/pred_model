#!/usr/bin/env python
# coding: utf-8
"""Fix the KOSPI merging process.

Restores data starting from 1995 and prevents duplicate Close columns,
making it fully consistent with SP500.csv and 10YUSB.csv.
"""

import os
import pandas as pd

def main():
    print("==================================================================")
    print("                RE-MERGING KOSPI PREDICTIONS (v2.1)               ")
    print("==================================================================")

    # File paths
    m1980_base_path = 'docs/KOSPI_M1980.csv'
    m2000_base_path = 'docs/KOSPI_M2000.csv'
    m1980_f6_path = 'output/KOSPI_M1980_F6.csv'
    m2000_f6_path = 'output/KOSPI_M2000_F6.csv'
    output_path = 'output/KOSPI.csv'

    # Check for file existence
    for p in [m1980_base_path, m2000_base_path, m1980_f6_path, m2000_f6_path]:
        if not os.path.exists(p):
            print(f"[ERROR] Required file not found: {p}")
            return

    # Load dataframes
    print("[MERGE] Loading datasets...")
    df_1980_base = pd.read_csv(m1980_base_path, index_col='Date', parse_dates=True)
    df_2000_base = pd.read_csv(m2000_base_path, index_col='Date', parse_dates=True)
    df_1980_f6 = pd.read_csv(m1980_f6_path, index_col='Date', parse_dates=True)
    df_2000_f6 = pd.read_csv(m2000_f6_path, index_col='Date', parse_dates=True)

    print(f"  - M1980 Base: {df_1980_base.shape}")
    print(f"  - M2000 Base: {df_2000_base.shape}")
    print(f"  - M1980 F6:   {df_1980_f6.shape}")
    print(f"  - M2000 F6:   {df_2000_f6.shape}")

    # Merge M1980 predictions
    print("[MERGE] Merging M1980 datasets...")
    df_1980 = df_1980_base.join(df_1980_f6, how='outer')

    # Merge M2000 predictions (drop Close first to avoid conflicts/redundancy)
    print("[MERGE] Merging M2000 datasets...")
    df_2000_base_clean = df_2000_base.drop(columns=['KOSPI_Close'], errors='ignore')
    df_2000 = df_2000_base_clean.join(df_2000_f6, how='outer')

    # Merge M1980 and M2000
    print("[MERGE] Joining M1980 and M2000 datasets...")
    df_merged = df_1980.join(df_2000, how='outer')

    # Sort index by Date
    df_merged = df_merged.sort_index()

    # Drop rows where M1980 columns are missing, to match SP500 style (keep from 1995)
    # This avoids truncating data before 2007 (since M2000 is NaN before 2007)
    df_merged = df_merged.dropna(subset=['KOSPI_M1980_F12', 'KOSPI_M1980_F24', 'KOSPI_M1980_F6'])

    # Reorder columns as requested:
    column_order = [
        'KOSPI_M1980_F12',
        'KOSPI_M1980_F24',
        'KOSPI_M2000_F12',
        'KOSPI_M2000_F24',
        'KOSPI_M1980_F6',
        'KOSPI_M2000_F6',
        'KOSPI_Close'
    ]
    
    # Check if any requested column is missing
    missing_cols = [c for c in column_order if c not in df_merged.columns]
    if missing_cols:
        print(f"[ERROR] Missing required columns after merge: {missing_cols}")
        print(f"Available columns: {df_merged.columns.tolist()}")
        return

    df_final = df_merged[column_order]

    # Save output
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df_final.to_csv(output_path)
    
    print("\n==================================================================")
    print(f"[SUCCESS] Merged KOSPI predictions saved to: {output_path}")
    print(f"Final shape: {df_final.shape}")
    print(f"Available columns in order: {df_final.columns.tolist()}")
    print(f"Date range: {df_final.index.min()} to {df_final.index.max()}")
    print(f"Null counts:\n{df_final.isnull().sum()}")
    print("==================================================================")

if __name__ == "__main__":
    main()
