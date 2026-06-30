import pandas as pd
import numpy as np

def check_parity(path, name):
    print(f"\n==========================================")
    print(f"Checking repeat settings for {name} in {path}")
    try:
        df = pd.read_csv(path)
        if 'Date' not in df.columns:
            return
        df['Date'] = pd.to_datetime(df['Date'])
        
        pred_cols = [c for c in df.columns if 'F12' in c or 'F24' in c]
        for col in pred_cols:
            print(f"\nColumn: {col}")
            # Period 1: Up to 2015-12-31
            p1 = df[df['Date'] <= '2015-12-31'][col].dropna()
            # Period 2: 2016-01-01 to 2025-12-31
            p2 = df[(df['Date'] > '2015-12-31') & (df['Date'] < '2026-01-01')][col].dropna()
            # Period 3: From 2026-01-01
            p3 = df[df['Date'] >= '2026-01-01'][col].dropna()
            
            for label, data in [("Up to 2015-12-31", p1), ("2016-01-01 to 2025-12-31", p2), ("From 2026-01-01", p3)]:
                if len(data) == 0:
                    print(f"  - {label}: No data")
                    continue
                
                # Check if all values are multiples of 2
                all_even = True
                odd_values = []
                for val in data:
                    # check if the value is an integer and is odd
                    if abs(val - round(val)) < 1e-7:
                        ival = int(round(val))
                        if ival % 2 != 0:
                            all_even = False
                            odd_values.append(ival)
                    else:
                        # Non-integer value
                        all_even = False
                
                odd_sample = odd_values[:10]
                if all_even:
                    print(f"  - {label}: {len(data)} values. ALL are even (multiples of 2.0). SUGGESTS REPEAT=50.")
                else:
                    print(f"  - {label}: {len(data)} values. Found odd values (e.g. {odd_sample}). SUGGESTS REPEAT=100.")
    except Exception as e:
        print(f"Error checking: {e}")

check_parity("/Users/jwlee/project/pred_model/data/rebuilt/SP500.csv", "SP500")
check_parity("/Users/jwlee/project/pred_model/data/rebuilt/NASDAQ.csv", "NASDAQ")
check_parity("/Users/jwlee/project/pred_model/data/rebuilt/KOSPI.csv", "KOSPI")
check_parity("/Users/jwlee/project/pred_model/data/rebuilt/USDKRW.csv", "USDKRW")
