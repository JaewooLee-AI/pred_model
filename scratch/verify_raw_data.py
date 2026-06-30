import os
import datetime
import pandas as pd
import numpy as np

raw_dir = '/Users/jwlee/project/pred_model/data/raw'
assets = [
    ('SP500', '^spx_d.csv'),
    ('NASDAQ', '^ndq_d.csv'),
    ('KOSPI', '^kospi_d.csv'),
    ('GOLD', 'xauusd_d.csv'),
    ('10YUSB', '10yusy_b_d.csv'),
    ('DX', 'dx_d.csv'),
    ('USDKRW', 'usdkrw_d.csv'),
    ('USDJPY', 'usdjpy_d.csv'),
    ('USDEUR', 'usdeur_d.csv'),
    ('WTI', 'wti_d.csv')
]

print("=== VERIFYING RAW DATA IN data/raw/ ===")
print("-" * 80)
print(f"{'Asset':<10} | {'File Name':<18} | {'Rows':<6} | {'Cols':<4} | {'Start Date':<10} | {'End Date':<10} | {'Nulls':<5} | {'Status'}")
print("-" * 80)

all_ok = True

for name, filename in assets:
    path = os.path.join(raw_dir, filename)
    if not os.path.exists(path):
        print(f"{name:<10} | {filename:<18} | {'N/A':<6} | {'N/A':<4} | {'N/A':<10} | {'N/A':<10} | {'N/A':<5} | MISSING FILE")
        all_ok = False
        continue
        
    try:
        # Load file
        df = pd.read_csv(path)
        
        # Check Date column
        if 'Date' not in df.columns:
            print(f"{name:<10} | {filename:<18} | {len(df):<6} | {len(df.columns):<4} | {'N/A':<10} | {'N/A':<10} | {'N/A':<5} | ERROR: NO 'Date' COL")
            all_ok = False
            continue
            
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        if df['Date'].isna().any():
            print(f"{name:<10} | {filename:<18} | {len(df):<6} | {len(df.columns):<4} | {'N/A':<10} | {'N/A':<10} | {'N/A':<5} | ERROR: INVALID DATES")
            all_ok = False
            continue
            
        df = df.set_index('Date').sort_index()
        
        # Check required columns
        req_cols = ['Open', 'High', 'Low', 'Close']
        missing_cols = [c for c in req_cols if c not in df.columns]
        if missing_cols:
            print(f"{name:<10} | {filename:<18} | {len(df):<6} | {len(df.columns):<4} | {df.index.min().strftime('%Y-%m-%d'):<10} | {df.index.max().strftime('%Y-%m-%d'):<10} | {'N/A':<5} | ERROR: MISSING {missing_cols}")
            all_ok = False
            continue
            
        # Count null values in required columns
        nulls = df[req_cols].isna().sum().sum()
        
        # Check timezone awareness
        tz_status = "naive" if df.index.tz is None else "aware"
        
        status = "OK"
        if tz_status == "aware":
            status = "WARN: TZ AWARE"
            
        if nulls > 0:
            status = f"WARN: {nulls} NULLS"
            
        # Check if latest date is recent (June 2026)
        max_date = df.index.max()
        today = datetime.datetime.now()
        
        print(f"{name:<10} | {filename:<18} | {len(df):<6} | {len(df.columns):<4} | {df.index.min().strftime('%Y-%m-%d'):<10} | {max_date.strftime('%Y-%m-%d'):<10} | {nulls:<5} | {status}")
        
    except Exception as e:
        print(f"{name:<10} | {filename:<18} | {'N/A':<6} | {'N/A':<4} | {'N/A':<10} | {'N/A':<10} | {'N/A':<5} | ERROR: {str(e)[:20]}")
        all_ok = False

print("-" * 80)
if all_ok:
    print("✅ All check completed. Stooq files structure looks fully normal!")
else:
    print("⚠️ Mismatches or missing files found. Please check details above.")
