import pandas as pd
import os

base_dir = "/Users/jwlee/project/pred_model"
rebuilt_path = os.path.join(base_dir, "data", "rebuilt", "SP500.csv")

df = pd.read_csv(rebuilt_path, index_col='Date', parse_dates=True).sort_index()

cols = ["SP500_M1980_F12", "SP500_M1980_F24", "SP500_M2000_F12", "SP500_M2000_F24"]
cols = [c for c in cols if c in df.columns]

print(f"Columns found in SP500.csv: {df.columns.tolist()}")
print(f"Index range: {df.index.min()} to {df.index.max()}")
print("\n### Forecast Period Data Completeness (2026-07-03 to 2027-05-07)")
fc_df = df.loc["2026-07-03":"2027-05-07"]
print(f"Total weeks in forecast period: {len(fc_df)}")
for c in cols:
    non_null = fc_df[c].notna().sum()
    print(f"- {c}: {non_null} / {len(fc_df)} non-null values")

print("\n### Tail of Forecast Period Rows:")
print(fc_df[cols].tail(10))
