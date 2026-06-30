import pandas as pd
import os

def clean_csv():
    filepath = 'output/SP500.csv'
    if not os.path.exists(filepath):
        print(f"Error: {filepath} not found.")
        return
        
    df = pd.read_csv(filepath, index_col=0, parse_dates=True)
    
    # Columns to drop
    cols_to_drop = [
        'SP500_VOL_12_Close', 
        'SP500_VOL_12_Open', 
        'SP500_M1980_F6_VOL', 
        'SP500_M2000_F6_VOL',
        'SP500_VOL_12' # Just in case
    ]
    
    dropped_cols = []
    for col in cols_to_drop:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)
            dropped_cols.append(col)
            
    if dropped_cols:
        df.to_csv(filepath)
        print(f"Successfully dropped columns: {', '.join(dropped_cols)}")
    else:
        print("No target columns found to drop.")

if __name__ == '__main__':
    clean_csv()
