import pandas as pd
import numpy as np
import os

# 1. Load original F12/F24 data
print("Loading original M1980 and M2000 data...")
m1980_orig = pd.read_csv('docs/10YUSB_M1980.csv', index_col='Date', parse_dates=True)
m2000_orig = pd.read_csv('docs/10YUSB_M2000.csv', index_col='Date', parse_dates=True)

# 2. Load newly generated F6 data
print("Loading newly generated F6 data...")
m1980_f6 = pd.read_csv('output/10YUSB_M1980_F6.csv', index_col='Date', parse_dates=True)
m2000_f6 = pd.read_csv('output/10YUSB_M2000_F6.csv', index_col='Date', parse_dates=True)

# Rename F6 columns to ensure consistency if they don't match exactly
m1980_f6.columns = ['10YUSB_M1980_F6']
m2000_f6.columns = ['10YUSB_M2000_F6']

# 3. Merge F6 into original DataFrames
print("Merging F6 into original datasets...")
m1980 = m1980_orig.join(m1980_f6, how='outer')
m2000 = m2000_orig.join(m2000_f6, how='outer')

# 4. Merge M1980 and M2000 into a single consolidated DataFrame
print("Combining M1980 and M2000 into a single file...")
m2000 = m2000.drop(columns=['10YUSB_Close'], errors='ignore')
df = m1980.join(m2000, how='outer')
df = df.sort_index()

# Forward fill the close price
df['10YUSB_Close'] = df['10YUSB_Close'].ffill()

# Rearrange columns logically
cols = [
    '10YUSB_M1980_F6', '10YUSB_M1980_F12', '10YUSB_M1980_F24',
    '10YUSB_M2000_F6', '10YUSB_M2000_F12', '10YUSB_M2000_F24',
    '10YUSB_Close'
]
available_cols = [c for c in cols if c in df.columns]
df = df[available_cols]

# Save to output/10YUSB.csv
out_path = 'output/10YUSB.csv'
df.to_csv(out_path)
print(f"\nSuccessfully merged and created {out_path}")
print(df.tail(10))
