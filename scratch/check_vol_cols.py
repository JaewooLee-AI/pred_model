import pandas as pd

raw = pd.read_csv('datasets/^spx_d_1980.csv', index_col=0, parse_dates=True)
vol_cols = [c for c in raw.columns if 'VOL' in c.upper()]
print(f"Volatility Columns in Raw Data: {vol_cols}")
