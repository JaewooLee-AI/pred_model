import pandas as pd
import os

def fix_master(asset_name, f6_file):
    print(f"Fixing output/{asset_name}.csv...")
    docs_file = f"docs/{asset_name}_M2000.csv"
    
    if not os.path.exists(docs_file):
        print(f"  -> Error: {docs_file} not found.")
        return
        
    df = pd.read_csv(docs_file, index_col='Date', parse_dates=True)
    
    if os.path.exists(f6_file):
        f6_df = pd.read_csv(f6_file, index_col='Date', parse_dates=True)
        if 'F6' in df.columns:
            df = df.drop(columns=['F6'])
            
        # Rename the first column to 'F6'
        col_name = f6_df.columns[0]
        f6_series = f6_df[[col_name]].rename(columns={col_name: 'F6'})
        
        df = df.join(f6_series, how='left')
        print(f"  -> Merged F6 scores from {f6_file}")
    else:
        print(f"  -> Warning: {f6_file} not found, skipping F6 merge.")
        
    df.to_csv(f"output/{asset_name}.csv")
    print(f"  -> Successfully restored full columns to output/{asset_name}.csv")

if __name__ == '__main__':
    # Fix WTI using the misnamed F6 file we discovered earlier
    fix_master('WTI', 'output/SP500_M2000_F6.csv')
    
    # Fix USDEUR using its F6 file
    fix_master('USDEUR', 'output/USDEUR_M2000_F6.csv')
