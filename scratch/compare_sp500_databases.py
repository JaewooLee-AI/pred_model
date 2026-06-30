import pandas as pd
import numpy as np

def compare_sp500():
    p1 = "data/rebuilt/SP500.csv"
    p2 = "data/rebuilt/SP500_M1980.csv"
    
    print(f"Loading {p1} and {p2}...")
    df1 = pd.read_csv(p1)
    df2 = pd.read_csv(p2)
    
    df1['Date'] = pd.to_datetime(df1['Date'])
    df2['Date'] = pd.to_datetime(df2['Date'])
    
    merged = pd.merge(df1, df2, on='Date', suffixes=('_comb', '_m1980'))
    print(f"Merged row count: {len(merged)}")
    
    # Compare SP500_M1980_F12
    col_comb = 'SP500_M1980_F12_comb'
    col_m1980 = 'SP500_M1980_F12_m1980'
    
    if col_comb in merged.columns and col_m1980 in merged.columns:
        valid = merged[[col_comb, col_m1980]].dropna()
        print(f"\nSP500_M1980_F12 comparison ({len(valid)} valid rows):")
        diff = (valid[col_comb] - valid[col_m1980]).abs()
        exact = (diff == 0).sum()
        print(f"  - Exact matches: {exact} / {len(valid)} ({exact/len(valid)*100:.2f}%)")
        print(f"  - Mean Absolute Difference: {diff.mean():.4f}")
        print(f"  - Max Difference: {diff.max():.4f}")
        
        # Print a few sample rows where they differ
        differing = merged[merged[col_comb] != merged[col_m1980]][['Date', col_comb, col_m1980]].dropna().head(15)
        if not differing.empty:
            print("\nSample differing rows:")
            print(differing.to_string(index=False))
            
    # Compare SP500_M1980_F24
    col_comb_24 = 'SP500_M1980_F24_comb'
    col_m1980_24 = 'SP500_M1980_F24_m1980'
    if col_comb_24 in merged.columns and col_m1980_24 in merged.columns:
        valid_24 = merged[[col_comb_24, col_m1980_24]].dropna()
        print(f"\nSP500_M1980_F24 comparison ({len(valid_24)} valid rows):")
        diff_24 = (valid_24[col_comb_24] - valid_24[col_m1980_24]).abs()
        exact_24 = (diff_24 == 0).sum()
        print(f"  - Exact matches: {exact_24} / {len(valid_24)} ({exact_24/len(valid_24)*100:.2f}%)")
        print(f"  - Mean Absolute Difference: {diff_24.mean():.4f}")
        print(f"  - Max Difference: {diff_24.max():.4f}")

compare_sp500()
