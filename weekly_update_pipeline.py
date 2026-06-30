import os
import pandas as pd
from datetime import timedelta

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASETS_DIR = os.path.join(BASE_DIR, 'data', 'raw')
MODELS_DIR = os.path.join(BASE_DIR, 'data', 'rebuilt')

# (Asset Name, Daily Dataset filename)
ASSETS = [
    ('SP500', '^spx_d_1980.csv'),
    ('NASDAQ', '^ndq_d_1980.csv'),
    ('KOSPI', '^kospi_d_1980.csv'),
    ('GOLD', 'xauusd_d_1980.csv'),
    ('10YUSB', '10yusy_b_d_1980.csv'),
    ('DX', 'dx_d_1980.csv'),
    ('USDKRW', 'usdkrw_d_1980.csv'),
    ('USDJPY', 'usdjpy_d_1980.csv'),
    ('USDEUR', 'usdeur_d_2000.csv'),
    ('WTI', 'wti_d_2000.csv')
]

def check_updates():
    print("=== Weekly Automation Pipeline: Missing Data Check ===")
    all_clean = True
    
    for asset, raw_filename in ASSETS:
        raw_path = os.path.join(DATASETS_DIR, raw_filename)
        if not os.path.exists(raw_path):
            print(f"[ERROR] Could not find raw daily data for {asset}: {raw_filename}")
            continue
                
        model_path = os.path.join(MODELS_DIR, f"{asset}.csv")
        if not os.path.exists(model_path):
            print(f"[ERROR] Could not find model file for {asset}: {model_path}")
            continue
            
        try:
            raw_df = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        except Exception as e:
            print(f"[ERROR] Loading {raw_path}: {e}")
            continue
            
        week_groups = [g for n, g in raw_df.groupby(pd.Grouper(freq='W'))]
        expected_e_dates = []
        for g in week_groups:
            if len(g) > 0:
                t_date = g.index.max()
                e_date = t_date + timedelta(days=7 * 50)
                expected_e_dates.append(e_date.strftime("%Y-%m-%d"))
                
        try:
            model_df = pd.read_csv(model_path)
            actual_dates = set(model_df['Date'].astype(str).tolist())
        except Exception as e:
            print(f"[ERROR] Loading {model_path}: {e}")
            continue
            
        missing_dates = [d for d in expected_e_dates if d not in actual_dates]
        recent_missing = missing_dates[-10:] if len(missing_dates) > 10 else missing_dates
        
        if missing_dates:
            print(f"[{asset}] Needs Update! Found {len(missing_dates)} missing weeks total.")
            print(f"      -> Recent missing targets: {recent_missing}")
            all_clean = False
        else:
            print(f"[{asset}] Up to date. No new weeks to generate.")
            
    if all_clean:
        print("\n✅ All 10 assets are fully up to date! Nothing to run.")
    else:
        print("\n⚠️ Found missing updates. In production, the DTW model engine would be triggered here.")

if __name__ == '__main__':
    check_updates()
