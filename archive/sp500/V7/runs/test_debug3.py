import pandas as pd
import numpy as np

df = pd.read_csv('../outputs/SP500_V5_Features.csv')
df['Date'] = pd.to_datetime(df['Date'])
target_col = 'Target_KAMA'

track_a_features = [
    'SP500_M1980_F6_Frac', 'SP500_M1980_F12_Frac', 'SP500_M1980_F24_Frac', 
    'SP500_M1980_VOL4_F6_Frac', 'Spread_A_F24_F6', 'Spread_A_F12_F6'
]

initial_train_size = 200
step_size = 10

valid_a_idx = df.dropna(subset=[target_col] + track_a_features).index
start_a = valid_a_idx[0]

for i in range(start_a + initial_train_size, len(df), step_size):
    test_end = min(i + step_size, len(df))
    test_df = df.iloc[i:test_end].dropna(subset=track_a_features)
    if len(test_df) > 0:
        print("First valid test_df at i=", i, "Date:", test_df['Date'].min())
        break
