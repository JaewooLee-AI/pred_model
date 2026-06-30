import os
import pandas as pd

def purify_nasdaq():
    base_dir = "/Users/jwlee/project/pred_model"
    raw_path = os.path.join(base_dir, "data", "raw", "^ndq_d.csv")
    rebuilt_path = os.path.join(base_dir, "data", "rebuilt", "NASDAQ.csv")
    
    if not os.path.exists(rebuilt_path):
        print(f"NASDAQ rebuilt file not found: {rebuilt_path}")
        return
    if not os.path.exists(raw_path):
        print(f"NASDAQ raw daily file not found: {raw_path}")
        return
        
    print("Reading NASDAQ datasets...")
    # 1. Group raw daily dates to find valid historical weekly business-day endings
    raw_df = pd.read_csv(raw_path, index_col='Date', parse_dates=True).sort_index()
    raw_week_dates = set([g.index.max().strftime('%Y-%m-%d') for n, g in raw_df.groupby(pd.Grouper(freq='W')) if len(g) > 0])
    
    # 2. Generate future calendar Friday dates from 1995 to 2030 to protect predictions extended into the future
    all_fridays = set(pd.date_range(start='1995-01-01', end='2030-01-01', freq='W-FRI').strftime('%Y-%m-%d'))
    
    # Merge both to form a solid list of valid weekly business dates
    valid_dates = raw_week_dates.union(all_fridays)
    
    # 3. Load polluted rebuilt database and filter
    df = pd.read_csv(rebuilt_path)
    print(f"Original polluted rows count: {len(df)}")
    
    df['Date_str'] = pd.to_datetime(df['Date'], errors='coerce').dt.strftime('%Y-%m-%d')
    
    # Filter to keep only rows matching valid weekly Friday/business-end dates
    df_clean = df[df['Date_str'].isin(valid_dates) & df['Date_str'].notna()].copy()
    df_clean = df_clean.drop(columns=['Date_str'])
    
    # Ensure correct sorting
    df_clean['ParsedDate'] = pd.to_datetime(df_clean['Date'])
    df_clean = df_clean.sort_values('ParsedDate').drop(columns=['ParsedDate'])
    
    # Save back
    df_clean.to_csv(rebuilt_path, index=False)
    print(f"[SUCCESS] Purified NASDAQ.csv saved! Clean weekly rows remaining: {len(df_clean)}")

if __name__ == "__main__":
    purify_nasdaq()
