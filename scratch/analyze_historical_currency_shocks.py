import pandas as pd
import numpy as np
import os

def load_and_clean(file_path, close_col, name):
    df = pd.read_csv(file_path, index_col='Date', parse_dates=True).sort_index()
    # Filter only historical data (where close is not na)
    df = df[df[close_col].notna()]
    return df[[close_col]].rename(columns={close_col: name})

base_dir = "data/rebuilt"
kospi = load_and_clean(os.path.join(base_dir, "KOSPI_M1980.csv"), "KOSPI_Close", "KOSPI")
nasdaq = load_and_clean(os.path.join(base_dir, "NASDAQ_M1980.csv"), "NASDAQ_Close", "NASDAQ")
sp500 = load_and_clean(os.path.join(base_dir, "SP500_M1980.csv"), "SP500_Close", "SP500")
usdjpy = load_and_clean(os.path.join(base_dir, "USDJPY_M1980.csv"), "USDJPY_Close", "USDJPY")
dx = load_and_clean(os.path.join(base_dir, "DX_M1980.csv"), "DX_Close", "DX")

# Merge all historical data
m = kospi.merge(nasdaq, left_index=True, right_index=True, how='inner')
m = m.merge(sp500, left_index=True, right_index=True, how='inner')
m = m.merge(usdjpy, left_index=True, right_index=True, how='inner')
m = m.merge(dx, left_index=True, right_index=True, how='inner')

# Calculate rolling 4-week changes
m["DX_4w_change"] = m["DX"].pct_change(4) * 100
m["USDJPY_4w_change"] = m["USDJPY"].pct_change(4) * 100

# Next 4-week equity returns to see the aftermath
m["KOSPI_next_4w"] = m["KOSPI"].pct_change(4).shift(-4) * 100
m["NASDAQ_next_4w"] = m["NASDAQ"].pct_change(4).shift(-4) * 100
m["SP500_next_4w"] = m["SP500"].pct_change(4).shift(-4) * 100

# Concurrent 4-week equity returns
m["KOSPI_4w"] = m["KOSPI"].pct_change(4) * 100
m["NASDAQ_4w"] = m["NASDAQ"].pct_change(4) * 100
m["SP500_4w"] = m["SP500"].pct_change(4) * 100

# Define "Double Strong" shock: DX increases and USDJPY decreases over 4 weeks
# To make it significant, let's filter for DX change > 1% and USDJPY change < -1%
shock_cond = (m["DX_4w_change"] > 1.0) & (m["USDJPY_4w_change"] < -1.0)
shocks = m[shock_cond].copy()

print(f"Total historical weeks analyzed: {len(m)}")
print(f"Number of weeks matching 'Double Strong' Currency shock (DX > +1%, USDJPY < -1% over 4 weeks): {len(shocks)}")
print("\n### HISTORICAL SAMPLES OF DOUBLE STRONG SHOCKS AND EQUITY RETURNS")
print(shocks[["DX_4w_change", "USDJPY_4w_change", "SP500_4w", "NASDAQ_4w", "KOSPI_4w"]].head(30).to_markdown())

print("\n### AVERAGE EQUITY RETURNS DURING AND AFTER SHOCKS")
print(f"Average SP500 4w return during shock: {shocks['SP500_4w'].mean():.2f}% (vs historical average: {m['SP500_4w'].mean():.2f}%)")
print(f"Average NASDAQ 4w return during shock: {shocks['NASDAQ_4w'].mean():.2f}% (vs historical average: {m['NASDAQ_4w'].mean():.2f}%)")
print(f"Average KOSPI 4w return during shock: {shocks['KOSPI_4w'].mean():.2f}% (vs historical average: {m['KOSPI_4w'].mean():.2f}%)")

print("\nAverage SP500 return 4w AFTER shock: {0:.2f}%".format(shocks['SP500_next_4w'].mean()))
print("Average NASDAQ return 4w AFTER shock: {0:.2f}%".format(shocks['NASDAQ_next_4w'].mean()))
print("Average KOSPI return 4w AFTER shock: {0:.2f}%".format(shocks['KOSPI_next_4w'].mean()))

# Find the worst drawdowns during these shocks
print("\n### WORST EQUITY RETURNS DURING SHOCK WEEKS")
print(f"Worst SP500 4w return during shock: {shocks['SP500_4w'].min():.2f}%")
print(f"Worst NASDAQ 4w return during shock: {shocks['NASDAQ_4w'].min():.2f}%")
print(f"Worst KOSPI 4w return during shock: {shocks['KOSPI_4w'].min():.2f}%")
