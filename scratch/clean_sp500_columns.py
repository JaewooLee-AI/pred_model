import pandas as pd
import os

base_dir = "/Users/jwlee/project/pred_model"
rebuilt_path = os.path.join(base_dir, "data", "rebuilt", "SP500.csv")

if os.path.exists(rebuilt_path):
    df = pd.read_csv(rebuilt_path)
    print(f"Original columns: {df.columns.tolist()}")
    
    # Identify columns to delete (any column containing '_F6' or '_VOL4_F6')
    cols_to_drop = [c for c in df.columns if '_F6' in c or '_VOL4_F6' in c]
    print(f"Columns to drop: {cols_to_drop}")
    
    if len(cols_to_drop) > 0:
        df = df.drop(columns=cols_to_drop)
        df.to_csv(rebuilt_path, index=False)
        print("\nColumns successfully deleted!")
        print(f"New columns list: {df.columns.tolist()}")
    else:
        print("\nNo matching columns to delete.")
else:
    print("SP500.csv does not exist.")
