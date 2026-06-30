#!/usr/bin/env python
import os
import sys
import subprocess
import pandas as pd

base_dir = '/Users/jwlee/project/pred_model/V3'
models_dir = os.path.join(base_dir, 'models')
datasets_dir = os.path.join(base_dir, 'datasets')
patch_script = os.path.join(base_dir, 'runs', 'patch_vol4_1995.py')

assets_map = {
    'SP500': '^spx_d_1980.csv',
    'KOSPI': '^kospi_d_1980.csv',
    'NASDAQ': '^ndq_d_1980.csv',
    'USDKRW': 'usdkrw_d_1980.csv',
    'GOLD': 'xauusd_d_1980.csv'
}

print("1. Cleaning up redundant M2000_VOL4_F6 columns...")
for asset in assets_map.keys():
    csv_path = os.path.join(models_dir, f"{asset}.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        col_to_drop = f"{asset}_M2000_VOL4_F6"
        if col_to_drop in df.columns:
            df.drop(columns=[col_to_drop], inplace=True)
            df.to_csv(csv_path, index=False)
            print(f"Dropped {col_to_drop} from {asset}.csv")

print("\n2. Launching background patching engines for 1995 data...")
processes = []
for asset, raw_csv in assets_map.items():
    raw_path = os.path.join(datasets_dir, raw_csv)
    master_path = os.path.join(models_dir, f"{asset}.csv")
    col_prefix = f"{asset}_M1980_VOL4_F6"
    
    log_file = open(os.path.join(base_dir, 'runs', f"patch_{asset}.log"), "w")
    cmd = [sys.executable, patch_script, asset, raw_path, master_path, col_prefix]
    
    p = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
    processes.append((asset, p))
    print(f"Launched {asset} engine (PID: {p.pid})")

print("\nAll tasks dispatched successfully!")
