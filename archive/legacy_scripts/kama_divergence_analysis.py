import pandas as pd
import numpy as np

assets = [
    ('SP500', 'V12', 'sp500'),
    ('NASDAQ', 'V7', 'ndq'),
    ('KOSPI', 'V3', 'kospi'),
    ('GOLD', 'V2', 'gold'),
    ('DX', 'V1', 'dx')
]

base_dir = '/Users/jwlee/project/pred_model'
results = []

for asset, ver, prefix in assets:
    csv_path = f"{base_dir}/{asset}/{ver}/outputs/{prefix}_{ver.lower()}_final_inference.csv"
    try:
        df = pd.read_csv(csv_path)
        df['Date'] = pd.to_datetime(df['Date'])
        
        close_col = f"{asset}_Close"
        
        # We need future prices. Let's calculate future returns.
        df['Fwd_4W'] = df[close_col].shift(-4) / df[close_col] - 1
        df['Fwd_12W'] = df[close_col].shift(-12) / df[close_col] - 1
        df['Fwd_24W'] = df[close_col].shift(-24) / df[close_col] - 1
        
        # Condition: Green Phase AND Price < KAMA
        condition = (df['Final_Signal'] == 1) & (df['Dist_KAMA'] < 0)
        
        events = df[condition]
        count = len(events)
        
        if count > 0:
            res = {
                'Asset': asset,
                'Events': count,
                '4W_WinRate(%)': (events['Fwd_4W'] > 0).mean() * 100,
                '4W_AvgRet(%)': events['Fwd_4W'].mean() * 100,
                '12W_WinRate(%)': (events['Fwd_12W'] > 0).mean() * 100,
                '12W_AvgRet(%)': events['Fwd_12W'].mean() * 100,
                '24W_WinRate(%)': (events['Fwd_24W'] > 0).mean() * 100,
                '24W_AvgRet(%)': events['Fwd_24W'].mean() * 100,
            }
            results.append(res)
            
    except Exception as e:
        print(f"Error processing {asset}: {e}")

res_df = pd.DataFrame(results)
pd.set_option('display.float_format', '{:.1f}'.format)
print("=== Exhaustive Investigation: Price drops below KAMA during Green Phase ===")
print(res_df.to_markdown(index=False))

