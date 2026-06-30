import pandas as pd
import os

base_dir = "/Users/jwlee/project/pred_model"
rebuilt_path = os.path.join(base_dir, "data", "rebuilt", "SP500.csv")

if os.path.exists(rebuilt_path):
    df = pd.read_csv(rebuilt_path, index_col='Date', parse_dates=True).sort_index()
    # Select target dates from the user's table to inspect
    target_dates = [
        "2026-06-26", "2026-07-03", "2026-07-10", "2026-07-17", "2026-07-24", "2026-07-31",
        "2026-10-16", "2026-10-23", "2026-10-30", "2026-11-06", "2026-11-13", "2026-11-20", "2026-11-27",
        "2026-12-04", "2026-12-11", "2026-12-18", "2026-12-25", "2027-01-01",
        "2027-01-29", "2027-02-05", "2027-05-14", "2027-05-21", "2027-05-28", "2027-06-03"
    ]
    target_dt = pd.to_datetime(target_dates)
    
    # Filter to only existing indices in df
    valid_dt = [d for d in target_dt if d in df.index]
    
    cols = [c for c in df.columns if c != 'Date']
    print("Underlying CPU database values for SP500:")
    print(df.loc[valid_dt, cols].to_string())
else:
    print("SP500.csv does not exist.")
