import os
import pandas as pd

raw_dir = '/Users/jwlee/project/pred_model/data/raw'
assets = [
    ('SP500', '^spx_d_1980.csv'),
    ('NASDAQ', '^ndq_d_1980.csv'),
    ('KOSPI', '^kospi_d_1980.csv'),
    ('GOLD', 'xauusd_d_1980.csv'),
    ('10YUSB', '10yusy_b_d_1980.csv'),
    ('DX', 'dx_d_1980.csv'),
    ('USDKRW', 'usdkrw_d_1980.csv'),
    ('USDJPY', 'usdjpy_d_1980.csv'),
    ('USDEUR', 'usdeur_d_2000.csv'),
    ('WTI', 'wti_d.csv') # Let's see if wti_d.csv or wti_d_2000.csv is used.
]

for name, filename in assets:
    path = os.path.join(raw_dir, filename)
    if os.path.exists(path):
        df = pd.read_csv(path, index_col=0, parse_dates=True)
        print(f"--- {name} ({filename}) ---")
        print(df.tail(3))
        print()
    else:
        print(f"--- {name} ({filename}) NOT FOUND ---")
