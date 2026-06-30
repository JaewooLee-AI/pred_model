import os
import pandas as pd

def clean_file(filename, reference_filename=None):
    path = os.path.join("data/rebuilt", filename)
    if not os.path.exists(path):
        return
        
    df = pd.read_csv(path)
    df['ParsedDate'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['ParsedDate']).sort_values('ParsedDate')
    
    orig_len = len(df)
    
    if reference_filename:
        ref_path = os.path.join("data/rebuilt", reference_filename)
        ref_df = pd.read_csv(ref_path)
        ref_dates = set(ref_df['Date'].astype(str).tolist())
        
        # We keep dates in ref_dates, plus any forecast dates (which are after the max ref_date)
        max_ref_date = pd.to_datetime(ref_df['Date']).max()
        
        # Keep row if it's in ref_dates or if its date is > max_ref_date and it's a weekly Friday (or close to it)
        clean_df = df[df['Date'].astype(str).isin(ref_dates) | (df['ParsedDate'] > max_ref_date)]
    else:
        # Generic cleanup: if multiple rows fall in the same calendar week, keep the latest one (max ParsedDate)
        df['Year'] = df['ParsedDate'].dt.isocalendar().year
        df['Week'] = df['ParsedDate'].dt.isocalendar().week
        
        # Sort so that the row with fewer NaNs or the latest date comes last, then drop duplicates
        # To be safe, we keep the one with max ParsedDate in each (Year, Week)
        clean_df = df.loc[df.groupby(['Year', 'Week'])['ParsedDate'].idxmax()]
        clean_df = clean_df.drop(columns=['Year', 'Week'])
        
    clean_df = clean_df.drop(columns=['ParsedDate'], errors='ignore')
    print(f"{filename:<25} | Original rows: {orig_len:<5} | Cleaned rows: {len(clean_df):<5} | Removed: {orig_len - len(clean_df)}")
    return clean_df

print("=== Simulation of Rebuilt CSV Weekly Cleanup ===")
clean_file("NASDAQ.csv", "NASDAQ_rebuilt_dtw.csv")
clean_file("10YUSB.csv")
clean_file("DX.csv")
clean_file("GOLD.csv")
clean_file("KOSPI.csv")
clean_file("USDKRW.csv")
clean_file("SP500.csv", "SP500_rebuilt_50rep.csv")
