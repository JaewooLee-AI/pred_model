import pandas as pd
import os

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

    merged_df = None

    for asset, filename in assets:
        file_path = os.path.join(base_dir, asset, 'V16_Strict_OOS', 'outputs', filename)
        if os.path.exists(file_path):
            print(f"Processing {asset}...")
            df = pd.read_csv(file_path)
            # Filter from 2026-05-29 onwards (our future forecast horizon)
            df = df[df['Date'] >= '2026-05-29'][['Date', 'Meta_Probability', 'Final_Signal']]
            df = df.rename(columns={'Meta_Probability': f'{asset}_Prob', 'Final_Signal': f'{asset}_Sig'})
            
            if merged_df is None:
                merged_df = df
            else:
                merged_df = pd.merge(merged_df, df, on='Date', how='outer')
        else:
            print(f"File not found: {file_path}")

    if merged_df is not None:
        merged_df = merged_df.sort_values('Date').reset_index(drop=True)
        out_path = os.path.join(base_dir, 'scratch', 'v16_aggregated_macro.csv')
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        merged_df.to_csv(out_path, index=False)
        print(f"Aggregated V16 data saved to {out_path}")
        
        # Display the table
        pd.set_option('display.max_columns', None)
        pd.set_option('display.max_rows', None)
        pd.set_option('display.width', 1000)
        print(merged_df.to_string(index=False))

if __name__ == '__main__':
    main()
