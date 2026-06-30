import pandas as pd
import numpy as np
import os

# Dynamic BASE_DIR
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def align_to_friday(date_series):
    diff = date_series.dt.weekday - 4
    diff = np.where(diff > 3, diff - 7, diff)
    diff = np.where(diff < -3, diff + 7, diff)
    return date_series - pd.to_timedelta(diff, unit='D')

def main():
    # Load S&P500 from the new V17 outputs, and the other 9 assets from their V16 Strict OOS outputs.
    assets = [
        ('SP500', 'total/V17/outputs/sp500_v17_final.csv'), # V17 version
        ('NASDAQ', 'pipeline/nasdaq/outputs/nasdaq_v16_final.csv'),
        ('KOSPI', 'pipeline/kospi/outputs/kospi_v16_final.csv'),
        ('DX', 'pipeline/dx/outputs/dx_v16_final.csv'),
        ('USDKRW', 'pipeline/usdkrw/outputs/usdkrw_v16_final.csv'),
        ('USDJPY', 'pipeline/usdjpy/outputs/usdjpy_v16_final.csv'),
        ('10YUSB', 'pipeline/10yusb/outputs/10yusb_v16_final.csv'),
        ('GOLD', 'pipeline/gold/outputs/gold_v16_final.csv'),
        ('USDEUR', 'pipeline/usdeur/outputs/usdeur_v16_final.csv'),
        ('WTI', 'pipeline/wti/outputs/wti_v16_final.csv')
    ]

    master_df = None

    for asset, relative_path in assets:
        file_path = os.path.join(BASE_DIR, relative_path)
        if os.path.exists(file_path):
            print(f"Reading {asset} from {file_path}...")
            df = pd.read_csv(file_path)
            df['Date'] = pd.to_datetime(df['Date'].astype(str).str.replace('.', '-'))
            
            # Align Date to closest Friday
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
        os.makedirs('outputs', exist_ok=True)
        out_path = 'outputs/master_macro_sheet.csv'
        master_df.to_csv(out_path, index=False)
        print(f"Master macro sheet created with {len(master_df)} rows and {len(master_df.columns)} columns.")
        print(f"Saved to {out_path}")
        
if __name__ == '__main__':
    main()
