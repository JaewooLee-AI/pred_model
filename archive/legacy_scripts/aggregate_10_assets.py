import pandas as pd
import os
import json

base_dir = '/Users/jwlee/project/pred_model'
assets = [
    ('SP500', 'V12'), ('NASDAQ', 'V7'), ('KOSPI', 'V3'),
    ('GOLD', 'V2'), ('10YUSB', 'V1'), ('DX', 'V1'),
    ('USDKRW', 'V2'), ('USDJPY', 'V1'), ('USDEUR', 'V1'), ('WTI', 'V1')
]

merged_df = None

for asset, ver in assets:
    file_path = os.path.join(base_dir, asset, ver, 'outputs', f"{asset.lower()}_{ver.lower()}_final_inference.csv")
    if os.path.exists(file_path):
        df = pd.read_csv(file_path)
        df = df[df['Date'] >= '2026-06-11'][['Date', 'Meta_Prob', 'Final_Signal']]
        df = df.rename(columns={'Meta_Prob': f'{asset}_Prob', 'Final_Signal': f'{asset}_Sig'})
        
        if merged_df is None:
            merged_df = df
        else:
            merged_df = pd.merge(merged_df, df, on='Date', how='outer')

if merged_df is not None:
    merged_df = merged_df.sort_values('Date').reset_index(drop=True)
    # Save to a temporary CSV for inspection
    out_path = os.path.join(base_dir, 'scratch', '10_assets_macro_h2_2026.csv')
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    merged_df.to_csv(out_path, index=False)
    print(f"Aggregated data saved to {out_path}")
    print(merged_df.head(10).to_string())
    print("\nDates where multiple assets have Prob < 0.44 (Risk Off clustering):")
    # Count how many assets have Signal == 0
    sig_cols = [c for c in merged_df.columns if c.endswith('_Sig')]
    merged_df['Risk_Count'] = (merged_df[sig_cols] == 0).sum(axis=1)
    
    print(merged_df[merged_df['Risk_Count'] >= 3][['Date', 'Risk_Count'] + [c.replace('_Sig', '_Prob') for c in sig_cols]].to_string())

