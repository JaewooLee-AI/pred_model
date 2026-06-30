import pandas as pd
import os

base_dir = "data/rebuilt"
for name in ["KOSPI_M1980", "NASDAQ_M1980", "SP500_M1980"]:
    file_path = os.path.join(base_dir, f"{name}.csv")
    df = pd.read_csv(file_path, index_col='Date', parse_dates=True).sort_index()
    # Check rows where the close price is not null
    close_col = [c for c in df.columns if "Close" in c][0]
    hist_df = df[df[close_col].notna()]
    print(f"{name}: First date: {hist_df.index.min()}, Last date: {hist_df.index.max()}, Total historical rows: {len(hist_df)}")
    print(hist_df[[close_col]].tail(15))
    print("-" * 50)
