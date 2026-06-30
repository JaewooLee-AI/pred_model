import pandas as pd
import os

base_dir = "/Users/jwlee/project/pred_model"
rebuilt_path = os.path.join(base_dir, "data", "rebuilt", "KOSPI.csv")

if os.path.exists(rebuilt_path):
    df = pd.read_csv(rebuilt_path, index_col='Date', parse_dates=True).sort_index()
    print("Database: KOSPI.csv")
    print(f"Total rows: {len(df)}")
    for col in ["KOSPI_M1980_F12", "KOSPI_M1980_F24", "KOSPI_M2000_F12", "KOSPI_M2000_F24"]:
        if col in df.columns:
            non_null = df[col].notna().sum()
            print(f"- {col}: {non_null} completed predictions")
else:
    print("KOSPI.csv does not exist.")
