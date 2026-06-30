import pandas as pd
import numpy as np

def compare_files(main_path, rebuilt_path, prefix):
    print(f"\n==========================================")
    print(f"Comparing {prefix}:")
    print(f"Main file: {main_path}")
    print(f"Rebuilt file: {rebuilt_path}")
    
    try:
        df_main = pd.read_csv(main_path)
        df_reb = pd.read_csv(rebuilt_path)
        
        df_main['Date'] = pd.to_datetime(df_main['Date'])
        df_reb['Date'] = pd.to_datetime(df_reb['Date'])
        
        # Merge on Date
        merged = pd.merge(df_main, df_reb, on='Date', suffixes=('_main', '_reb'))
        print(f"Merged row count: {len(merged)}")
        
        # Check columns
        cols_to_compare = []
        for col in df_main.columns:
            if col != 'Date' and col in df_reb.columns and ('F12' in col or 'F24' in col):
                cols_to_compare.append(col)
                
        print(f"Comparing columns: {cols_to_compare}")
        for col in cols_to_compare:
            col_main = f"{col}_main"
            col_reb = f"{col}_reb"
            
            non_null_both = merged[[col_main, col_reb]].dropna()
            print(f"\nColumn '{col}': {len(non_null_both)} rows have values in both.")
            
            if len(non_null_both) > 0:
                diff = non_null_both[col_main] - non_null_both[col_reb]
                abs_diff = diff.abs()
                exact_match = (diff == 0).sum()
                mean_abs_err = abs_diff.mean()
                max_err = abs_diff.max()
                
                print(f"  - Exact matches: {exact_match} / {len(non_null_both)} ({exact_match/len(non_null_both)*100:.2f}%)")
                print(f"  - Mean Absolute Difference: {mean_abs_err:.4f}")
                print(f"  - Max Difference: {max_err:.4f}")
                
                # Check different time periods
                for label, query in [
                    ("Up to 2015-12-31", "Date <= '2015-12-31'"),
                    ("2016-01-01 to 2025-12-31", "Date > '2015-12-31' and Date < '2026-01-01'"),
                    ("From 2026-01-01", "Date >= '2026-01-01'")
                ]:
                    sub = merged.query(query)[[col_main, col_reb, 'Date']].dropna()
                    if len(sub) > 0:
                        s_diff = sub[col_main] - sub[col_reb]
                        s_exact = (s_diff == 0).sum()
                        print(f"    * {label}: {s_exact} / {len(sub)} exact matches ({s_exact/len(sub)*100:.2f}%)")
                        if s_exact < len(sub):
                            print(f"      Mean Diff: {s_diff.abs().mean():.4f}, Max Diff: {s_diff.abs().max():.4f}")
    except Exception as e:
        print(f"Error comparing: {e}")

compare_files(
    "/Users/jwlee/project/pred_model/data/rebuilt/SP500.csv",
    "/Users/jwlee/project/pred_model/data/rebuilt/SP500_rebuilt_50rep.csv",
    "SP500"
)

compare_files(
    "/Users/jwlee/project/pred_model/data/rebuilt/KOSPI.csv",
    "/Users/jwlee/project/pred_model/data/rebuilt/KOSPI_rebuilt_50rep.csv",
    "KOSPI"
)

compare_files(
    "/Users/jwlee/project/pred_model/data/rebuilt/USDKRW.csv",
    "/Users/jwlee/project/pred_model/data/rebuilt/USDKRW_rebuilt_50rep.csv",
    "USDKRW"
)
