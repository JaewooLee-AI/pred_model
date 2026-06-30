#!/usr/bin/env python
# coding: utf-8
"""Master pipeline for generating USDKRW F12 and F24 ensemble predictions.
Creates targeted prediction scripts dynamically and executes them to generate the data,
then merges them into output/USDKRW.csv.
"""

import os
import subprocess
import pandas as pd
import time

def create_script(template_name, target_name, file_dataset, repeat_val, out_csv, column_name, t_future, n_steps):
    with open(template_name, 'r') as f:
        content = f.read()
    
    content = content.replace("FILENAME = 'datasets/^spx_d_1980.csv'", f"FILENAME = '{file_dataset}'")
    content = content.replace("FILENAME = 'datasets/^spx_d_2000.csv'", f"FILENAME = '{file_dataset}'")
    
    # Update REPEAT
    content = content.replace("REPEAT = 100", f"REPEAT = {repeat_val}")
    
    # Update outputs
    content = content.replace("'output/SP500_M1980_F6.csv'", f"'{out_csv}'")
    content = content.replace("'output/SP500_M2000_F6.csv'", f"'{out_csv}'")
    content = content.replace("'SP500_M1980_F6'", f"'{column_name}'")
    content = content.replace("'SP500_M2000_F6'", f"'{column_name}'")
    
    # Update Target Future and Steps for F12 / F24
    content = content.replace("T_FUTURE = 50", f"T_FUTURE = {t_future}")
    content = content.replace("n_steps = 6", f"n_steps = {n_steps}")
    content = content.replace('T_VER = "F6"', f'T_VER = "F{t_future}"')
    
    with open(target_name, 'w') as f:
        f.write(content)
    print(f"Created script: {target_name}")

def merge_results():
    print("\nMerging F12 and F24 results into output/USDKRW.csv...")
    
    # Read generated outputs
    df_1980_f12 = pd.read_csv('output/USDKRW_M1980_F12.csv', index_col='Date', parse_dates=True)
    df_2000_f12 = pd.read_csv('output/USDKRW_M2000_F12.csv', index_col='Date', parse_dates=True)
    df_1980_f24 = pd.read_csv('output/USDKRW_M1980_F24.csv', index_col='Date', parse_dates=True)
    df_2000_f24 = pd.read_csv('output/USDKRW_M2000_F24.csv', index_col='Date', parse_dates=True)
    
    # Combine newly generated features
    new_features = df_1980_f12.join([df_2000_f12, df_1980_f24, df_2000_f24], how='outer')
    
    master_path = 'output/USDKRW.csv'
    if os.path.exists(master_path):
        master = pd.read_csv(master_path, index_col='Date', parse_dates=True)
        # Drop old columns if they exist to overwrite with new VOL4-based ones
        cols_to_drop = [c for c in new_features.columns if c in master.columns]
        if cols_to_drop:
            master.drop(columns=cols_to_drop, inplace=True)
        # Outer join
        master = master.join(new_features, how='outer')
    else:
        master = new_features
        
    master.to_csv(master_path)
    print(f"Successfully saved updated features to {master_path}")

def main():
    print("=== USDKRW F12 & F24 GENERATION PIPELINE ===")
    
    # F12 Configuration
    create_script('fast_M1980_F6.py', 'USDKRW_M1980_F12.py', 'datasets/usdkrw_d_1980.csv', 50, 'output/USDKRW_M1980_F12.csv', 'USDKRW_M1980_F12', 12, 12)
    create_script('fast_M2000_F6.py', 'USDKRW_M2000_F12.py', 'datasets/usdkrw_d_2000.csv', 50, 'output/USDKRW_M2000_F12.csv', 'USDKRW_M2000_F12', 12, 12)
    
    # F24 Configuration
    create_script('fast_M1980_F6.py', 'USDKRW_M1980_F24.py', 'datasets/usdkrw_d_1980.csv', 50, 'output/USDKRW_M1980_F24.csv', 'USDKRW_M1980_F24', 24, 24)
    create_script('fast_M2000_F6.py', 'USDKRW_M2000_F24.py', 'datasets/usdkrw_d_2000.csv', 50, 'output/USDKRW_M2000_F24.csv', 'USDKRW_M2000_F24', 24, 24)

    scripts = [
        'USDKRW_M1980_F12.py', 'USDKRW_M2000_F12.py',
        'USDKRW_M1980_F24.py', 'USDKRW_M2000_F24.py'
    ]
    
    for i, script in enumerate(scripts):
        print(f"\n[{i+1}/4] Running {script}...")
        t0 = time.time()
        subprocess.run(['python', script], check=True)
        print(f"Finished {script} in {time.time()-t0:.1f}s")
        
    merge_results()
    print("\nALL F12 & F24 TASKS COMPLETED.")

if __name__ == "__main__":
    main()
