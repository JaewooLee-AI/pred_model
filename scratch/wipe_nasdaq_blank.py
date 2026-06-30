import os
import pandas as pd
import numpy as np

def wipe_nasdaq():
    base_dir = "/Users/jwlee/project/pred_model"
    sp500_path = os.path.join(base_dir, "data", "rebuilt", "SP500.csv")
    raw_path = os.path.join(base_dir, "data", "raw", "^ndq_d.csv")
    nasdaq_path = os.path.join(base_dir, "data", "rebuilt", "NASDAQ.csv")
    
    # 1. Read S&P 500 weekly dates as standard template
    sp500_df = pd.read_csv(sp500_path)
    weekly_dates = sp500_df[['Date']].copy()
    weekly_dates['ParsedDate'] = pd.to_datetime(weekly_dates['Date'])
    weekly_dates = weekly_dates.sort_values('ParsedDate').set_index('ParsedDate')
    
    # 2. Read raw daily NASDAQ close price
    raw_df = pd.read_csv(raw_path, index_col='Date', parse_dates=True).sort_index()
    # Group to weekly to get the matching weekly Friday close price
    weekly_close = raw_df[['Close']].groupby(pd.Grouper(freq='W')).last()
    weekly_close.columns = ['NASDAQ_Close']
    
    # 3. Join NASDAQ_Close onto the clean weekly date template
    blank_nasdaq = weekly_dates.join(weekly_close)
    
    # 4. Initialize empty prediction columns (NO F6 columns at all)
    target_cols = [
        'NASDAQ_M1980_F24', 'NASDAQ_M1980_F12',
        'NASDAQ_M2000_F24', 'NASDAQ_M2000_F12'
    ]
    for col in target_cols:
        blank_nasdaq[col] = np.nan
        
    # Re-order columns to match standard structure
    cols_order = ['NASDAQ_M1980_F24', 'NASDAQ_M1980_F12', 'NASDAQ_Close', 'NASDAQ_M2000_F24', 'NASDAQ_M2000_F12']
    blank_nasdaq = blank_nasdaq[cols_order]
    
    # Resolve Date column
    blank_nasdaq['Date'] = blank_nasdaq.index.strftime('%Y-%m-%d')
    # Move Date to the first column
    blank_nasdaq = blank_nasdaq[['Date'] + cols_order]
    blank_nasdaq = blank_nasdaq.reset_index(drop=True)
    
    # Save as clean database
    blank_nasdaq.to_csv(nasdaq_path, index=False)
    print(f"[SUCCESS] NASDAQ.csv has been wiped clean! Created perfect weekly skeleton with {len(blank_nasdaq)} rows.")
    print("All prediction score columns are initialized to NaN. F6 columns deleted.")

if __name__ == "__main__":
    wipe_nasdaq()
