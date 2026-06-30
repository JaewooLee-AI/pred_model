import os
import pandas as pd

rebuilt_dir = "data/rebuilt"
for f in sorted(os.listdir(rebuilt_dir)):
    if f.endswith(".csv"):
        path = os.path.join(rebuilt_dir, f)
        try:
            df = pd.read_csv(path)
            print(f"{f:<15} | len: {len(df):<5} | min date: {df['Date'].iloc[0]} | max date: {df['Date'].iloc[-1]}")
        except Exception as e:
            print(f"Error reading {f}: {e}")
