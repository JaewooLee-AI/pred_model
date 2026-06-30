import pandas as pd
import numpy as np

def inspect_csv(path):
    print(f"\n==========================================")
    print(f"Inspecting: {path}")
    try:
        df = pd.read_csv(path)
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        if 'Date' not in df.columns:
            print("No 'Date' column found!")
            return
        df['Date'] = pd.to_datetime(df['Date'])
        df = df.sort_values('Date')
        print(f"Date range: {df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}")
        
        # Check non-null counts for prediction columns
        pred_cols = [c for c in df.columns if 'F12' in c or 'F24' in c or 'F6' in c]
        for col in pred_cols:
            non_null = df[col].dropna()
            if len(non_null) > 0:
                print(f"Column '{col}': {len(non_null)} non-null values, range: {non_null.min()} to {non_null.max()}")
                # Print breakdown before 2016, between 2016-2025, and after 2026
                before_2016 = df[df['Date'] <= '2015-12-31'][col].dropna()
                between = df[(df['Date'] > '2015-12-31') & (df['Date'] < '2026-01-01')][col].dropna()
                after_2026 = df[df['Date'] >= '2026-01-01'][col].dropna()
                print(f"  - Up to 2015-12-31: {len(before_2016)} values")
                print(f"  - 2016-01-01 to 2025-12-31: {len(between)} values")
                print(f"  - From 2026-01-01: {len(after_2026)} values")
    except Exception as e:
        print(f"Error: {e}")

inspect_csv("/Users/jwlee/project/pred_model/data/rebuilt/SP500.csv")
inspect_csv("/Users/jwlee/project/pred_model/data/rebuilt/SP500_rebuilt_50rep.csv")
inspect_csv("/Users/jwlee/project/pred_model/data/rebuilt/SP500_M1980.csv")
inspect_csv("/Users/jwlee/project/pred_model/data/rebuilt/SP500_M2000.csv")
inspect_csv("/Users/jwlee/project/pred_model/data/rebuilt/NASDAQ.csv")
inspect_csv("/Users/jwlee/project/pred_model/data/rebuilt/KOSPI.csv")
inspect_csv("/Users/jwlee/project/pred_model/data/rebuilt/USDKRW.csv")
