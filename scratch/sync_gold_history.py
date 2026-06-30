import os
import pandas as pd

def sync_gold_prices():
    raw_path = "data/raw/xauusd_d.csv"
    rebuilt_path = "data/rebuilt/GOLD.csv"
    today = pd.to_datetime("2026-06-29") # Enforced today's local date
    
    if not os.path.exists(raw_path) or not os.path.exists(rebuilt_path):
        print("Required files not found!")
        return
        
    raw_df = pd.read_csv(raw_path, index_col='Date', parse_dates=True).sort_index()
    rebuilt_df = pd.read_csv(rebuilt_path)
    
    # Pre-parse dates to standard datetime for matching
    rebuilt_df['ParsedDate'] = pd.to_datetime(rebuilt_df['Date'].astype(str).str.replace('.', '-'), errors='coerce')
    
    # Weekly aggregation from daily raw closes
    raw_week = raw_df.groupby(pd.Grouper(freq='W')).agg({'Close': 'last'}).dropna(subset=['Close'])
    
    updated_count = 0
    cleared_count = 0
    
    for i, row in rebuilt_df.iterrows():
        idx = row['ParsedDate']
        if pd.notna(idx):
            # Guard: If date is in the future relative to today, enforce NaN
            if idx > today:
                if pd.notna(rebuilt_df.loc[i, 'GOLD_Close']):
                    rebuilt_df.loc[i, 'GOLD_Close'] = pd.NA
                    cleared_count += 1
                continue
                
            # Otherwise, sync from raw if missing
            if pd.isna(rebuilt_df.loc[i, 'GOLD_Close']):
                pos = raw_week.index.get_indexer([idx], method='nearest')[0]
                closest_date = raw_week.index[pos]
                if abs((closest_date - idx).days) <= 5:
                    rebuilt_df.loc[i, 'GOLD_Close'] = raw_week.loc[closest_date, 'Close']
                    updated_count += 1
                
    rebuilt_df.drop(columns=['ParsedDate'], inplace=True)
    rebuilt_df.to_csv(rebuilt_path, index=False)
    print(f"Successfully synced {updated_count} rows and cleared {cleared_count} future rows in {rebuilt_path}")

if __name__ == "__main__":
    sync_gold_prices()
