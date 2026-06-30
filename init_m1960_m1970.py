import pandas as pd
import os

base_dir = '/Users/jwlee/project/pred_model/data/rebuilt'

# Add M1960 to SP500 and 10YUSB
for asset in ['SP500', '10YUSB']:
    path = os.path.join(base_dir, f'{asset}.csv')
    if os.path.exists(path):
        df = pd.read_csv(path, index_col='Date', parse_dates=True)
        col12, col24 = f'{asset}_M1960_F12', f'{asset}_M1960_F24'
        if col12 not in df.columns: df[col12] = pd.NA
        if col24 not in df.columns: df[col24] = pd.NA
        df.to_csv(path)
        print(f"Added {col12} and {col24} to {asset}.csv")

# Add M1970 to USDJPY
asset = 'USDJPY'
path = os.path.join(base_dir, f'{asset}.csv')
if os.path.exists(path):
    df = pd.read_csv(path, index_col='Date', parse_dates=True)
    col12, col24 = f'{asset}_M1970_F12', f'{asset}_M1970_F24'
    if col12 not in df.columns: df[col12] = pd.NA
    if col24 not in df.columns: df[col24] = pd.NA
    df.to_csv(path)
    print(f"Added {col12} and {col24} to {asset}.csv")
