import pandas as pd
import numpy as np
import os

def align_to_friday(date_series):
    diff = date_series.dt.weekday - 4
    diff = np.where(diff > 3, diff - 7, diff)
    diff = np.where(diff < -3, diff + 7, diff)
    return date_series - pd.to_timedelta(diff, unit='D')

def main():
    base_dir = '/Users/jwlee/project/pred_model'
    assets = [
        ('SP500', 'sp500_v16_final.csv'),
        ('NASDAQ', 'nasdaq_v16_final.csv'),
        ('KOSPI', 'kospi_v16_final.csv'),
        ('DX', 'dx_v16_final.csv'),
        ('USDKRW', 'usdkrw_v16_final.csv'),
        ('USDJPY', 'usdjpy_v16_final.csv'),
        ('10YUSB', '10yusb_v16_final.csv'),
        ('GOLD', 'gold_v16_final.csv'),
        ('USDEUR', 'usdeur_v16_final.csv'),
        ('WTI', 'wti_v16_final.csv')
    ]

    master_df = None

    for asset, filename in assets:
        file_path = os.path.join(base_dir, asset, 'V16_Strict_OOS', 'outputs', filename)
        if os.path.exists(file_path):
            print(f"Reading {asset} from {file_path}...")
            df = pd.read_csv(file_path)
            df['Date'] = pd.to_datetime(df['Date'].astype(str).str.replace('.', '-'))
            
            # Align Date to closest Friday to resolve holiday/weekend differences
            df['Date'] = align_to_friday(df['Date'])
            df = df.groupby('Date').first().reset_index()
            
            # Select relevant columns for this asset
            cols_to_keep = ['Date']
            rename_dict = {}
            for col in df.columns:
                if col == 'Date':
                    continue
                # If the column name doesn't start with the asset name, prefix it
                if not col.upper().startswith(asset.upper() + '_') and not col.upper().startswith('SPREAD_'):
                    rename_dict[col] = f"{asset}_{col}"
                elif col.startswith('Spread_'):
                    rename_dict[col] = f"{asset}_{col}"
                else:
                    rename_dict[col] = col
            
            df = df.rename(columns=rename_dict)
            
            if master_df is None:
                master_df = df
            else:
                master_df = pd.merge(master_df, df, on='Date', how='outer')
        else:
            print(f"WARNING: File not found: {file_path}")

    if master_df is not None:
        master_df = master_df.sort_values('Date').reset_index(drop=True)
        # Drop dates that are outside the range of actual weekly data if needed
        # We can keep them and ffill them in model
        out_path = os.path.join(base_dir, 'scratch', 'master_macro_sheet.csv')
        master_df.to_csv(out_path, index=False)
        print(f"Master macro sheet created with {len(master_df)} rows and {len(master_df.columns)} columns.")
        print(f"Saved to {out_path}")
        
if __name__ == '__main__':
    main()
