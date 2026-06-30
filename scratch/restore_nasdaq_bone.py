import os
import pandas as pd

def restore_nasdaq_structural_bone():
    base_dir = "/Users/jwlee/project/pred_model"
    sp500_path = os.path.join(base_dir, "data", "rebuilt", "SP500.csv")
    nasdaq_path = os.path.join(base_dir, "data", "rebuilt", "NASDAQ.csv")
    
    if not os.path.exists(sp500_path):
        print(f"[ERROR] S&P 500 template file not found: {sp500_path}")
        return
    if not os.path.exists(nasdaq_path):
        print(f"[ERROR] NASDAQ rebuilt file not found: {nasdaq_path}")
        return
        
    print("Loading S&P 500 weekly date template...")
    sp500_df = pd.read_csv(sp500_path)
    # Extract only Date to build a clean weekly spine
    weekly_spine = sp500_df[['Date']].copy()
    weekly_spine['ParsedDate'] = pd.to_datetime(weekly_spine['Date'])
    weekly_spine = weekly_spine.sort_values('ParsedDate').set_index('ParsedDate')
    
    print("Loading polluted NASDAQ rebuilt file...")
    nasdaq_df = pd.read_csv(nasdaq_path)
    nasdaq_df['ParsedDate'] = pd.to_datetime(nasdaq_df['Date'])
    nasdaq_df = nasdaq_df.set_index('ParsedDate')
    
    # Identify and drop F6 related columns
    f6_cols = [c for c in nasdaq_df.columns if '_F6' in c or '_VOL4_F6' in c]
    if f6_cols:
        print(f"Dropping F6 columns from NASDAQ: {f6_cols}")
        nasdaq_df = nasdaq_df.drop(columns=f6_cols)
        
    # Join NASDAQ values onto the clean S&P 500 weekly Friday date index
    # This left-join dynamically restores all missing dates with NaN columns
    print("Re-aligning NASDAQ onto weekly spine...")
    restored_nasdaq = weekly_spine.join(nasdaq_df, lsuffix='_spine', rsuffix='')
    
    # Resolve Date column
    if 'Date' in restored_nasdaq.columns:
        restored_nasdaq['Date'] = restored_nasdaq.index.strftime('%Y-%m-%d')
    if 'Date_spine' in restored_nasdaq.columns:
        restored_nasdaq = restored_nasdaq.drop(columns=['Date_spine'])
        
    restored_nasdaq = restored_nasdaq.reset_index(drop=True)
    
    # Save the repaired clean NASDAQ.csv
    restored_nasdaq.to_csv(nasdaq_path, index=False)
    print(f"[SUCCESS] Repaired NASDAQ.csv saved! Aligned rows count: {len(restored_nasdaq)}")

if __name__ == "__main__":
    restore_nasdaq_structural_bone()
