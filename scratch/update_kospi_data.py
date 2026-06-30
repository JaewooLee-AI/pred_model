import os
import pandas as pd
import numpy as np

def main():
    base_dir = "/Users/jwlee/project/pred_model"
    rebuilt_path = os.path.join(base_dir, "data", "rebuilt", "KOSPI.csv")
    raw_path = os.path.join(base_dir, "data", "raw", "^kospi_d.csv")
    
    if not os.path.exists(rebuilt_path):
        print(f"[ERROR] Rebuilt KOSPI.csv file not found at: {rebuilt_path}")
        return
    if not os.path.exists(raw_path):
        print(f"[ERROR] Raw ^kospi_d.csv file not found at: {raw_path}")
        return
        
    print("Loading datasets...")
    # Load rebuilt
    rebuilt_df = pd.read_csv(rebuilt_path)
    rebuilt_df['ParsedDate'] = pd.to_datetime(rebuilt_df['Date'], errors='coerce')
    rebuilt_df = rebuilt_df.set_index('ParsedDate').sort_index()
    
    # Load raw
    raw_df = pd.read_csv(raw_path, index_col='Date', parse_dates=True).sort_index()
    
    # 1. Update Close prices for existing dates
    close_col = "KOSPI_Close"
    if close_col in rebuilt_df.columns:
        print("Updating KOSPI Close price...")
        raw_week = raw_df.groupby(pd.Grouper(freq='W')).agg({'Close': 'last'})
        raw_week = raw_week.dropna(subset=['Close'])
        
        # 실제 데이터가 존재하는 날짜까지만 업데이트
        max_raw_date = raw_week.index.max()
        print(f"Raw data maximum date: {max_raw_date.strftime('%Y-%m-%d')}")
        
        for idx in rebuilt_df.index:
            if idx <= max_raw_date:
                pos = raw_week.index.get_indexer([idx], method='nearest')[0]
                closest_date = raw_week.index[pos]
                if abs((closest_date - idx).days) <= 5:
                    rebuilt_df.loc[idx, close_col] = raw_week.loc[closest_date, 'Close']
                    
        # 실제 데이터 범위를 넘어가는 미래 예측 구간(Out-of-sample)은 NaN으로 두어야 하므로, 
        # 최대 raw 날짜 이전의 결측치만 forward fill
        rebuilt_df.loc[rebuilt_df.index <= max_raw_date, close_col] = rebuilt_df.loc[rebuilt_df.index <= max_raw_date, close_col].ffill()
        print(f"  -> Close price updated successfully up to {max_raw_date.strftime('%Y-%m-%d')}")
    else:
        print(f"[WARNING] {close_col} column not found in KOSPI.csv!")

    # 2. Drop unused F6 columns
    cols_to_drop = [
        'KOSPI_M1980_F6', 
        'KOSPI_M2000_F6', 
        'KOSPI_M1980_VOL4_F6', 
        'KOSPI_M2000_VOL4_F6'
    ]
    
    existing_drop_cols = [c for c in cols_to_drop if c in rebuilt_df.columns]
    if existing_drop_cols:
        print(f"Dropping unused F6 columns: {existing_drop_cols}")
        rebuilt_df = rebuilt_df.drop(columns=existing_drop_cols)
        print("  -> F6 columns dropped successfully.")
    else:
        print("No unused F6 columns found to drop.")
        
    # Re-standardize date index and save
    rebuilt_df['Date'] = rebuilt_df.index.strftime('%Y-%m-%d')
    
    # Save rebuilt file
    rebuilt_df.reset_index(drop=True).to_csv(rebuilt_path, index=False)
    print(f"Saved updated KOSPI data to {rebuilt_path}")
    
    # Print status
    updated_df = pd.read_csv(rebuilt_path, index_col='Date', parse_dates=True)
    print("\n--- Updated KOSPI.csv Properties ---")
    print(f"Total Rows: {len(updated_df)}")
    print(f"Columns: {updated_df.columns.tolist()}")
    print(f"KOSPI_Close non-null count: {updated_df['KOSPI_Close'].notna().sum()} / {len(updated_df)}")
    print("First 3 rows:")
    print(updated_df.head(3))
    print("Last 3 rows:")
    print(updated_df.tail(3))

if __name__ == '__main__':
    main()
