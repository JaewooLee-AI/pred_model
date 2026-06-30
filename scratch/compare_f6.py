import pandas as pd
import numpy as np

old_df = pd.read_csv('/Users/jwlee/project/pred_model/V3/models/SP500.csv')
new_df = pd.read_csv('/Users/jwlee/project/pred_model/V3/models/SP500_rebuilt_50rep.csv')

old_df['ParsedDate'] = pd.to_datetime(old_df['Date'], errors='coerce')
new_df['ParsedDate'] = pd.to_datetime(new_df['Date'], errors='coerce')

old_df = old_df.set_index('ParsedDate')
new_df = new_df.set_index('ParsedDate')

# Align dates
common_dates = old_df.index.intersection(new_df.index)

def compare_col(col_name):
    if col_name not in old_df.columns or col_name not in new_df.columns:
        print(f"Column {col_name} missing.")
        return
        
    old_vals = old_df.loc[common_dates, col_name]
    new_vals = new_df.loc[common_dates, col_name]
    
    # Drop rows where either is NaN
    valid = old_vals.notna() & new_vals.notna()
    old_valid = old_vals[valid]
    new_valid = new_vals[valid]
    
    diffs = (old_valid != new_valid)
    diff_count = diffs.sum()
    total_valid = len(old_valid)
    
    print(f"--- {col_name} ---")
    print(f"Total overlapping non-NaN rows: {total_valid}")
    print(f"Rows with DIFFERENT values: {diff_count} ({diff_count/total_valid*100:.2f}% of valid rows)")
    
    if diff_count > 0:
        print("Sample of differences (Old vs New):")
        sample_diffs = pd.DataFrame({
            'Old_Value': old_valid[diffs],
            'New_Value': new_valid[diffs]
        }).head(5)
        print(sample_diffs)
    else:
        print("All values are EXACTLY THE SAME.")
    print("\n")

compare_col('SP500_M1980_F6')
compare_col('SP500_M2000_F6')
