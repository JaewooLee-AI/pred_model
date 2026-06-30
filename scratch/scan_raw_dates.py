import os
import pandas as pd

raw_dir = "data/raw"
for f in sorted(os.listdir(raw_dir)):
    if f.endswith(".csv"):
        path = os.path.join(raw_dir, f)
        try:
            df = pd.read_csv(path, index_col=0, parse_dates=True)
            print(f"{f:<25} | min: {df.index.min().strftime('%Y-%m-%d')} | max: {df.index.max().strftime('%Y-%m-%d')} | len: {len(df)}")
        except Exception as e:
            print(f"Error reading {f}: {e}")
