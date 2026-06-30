import pandas as pd
import numpy as np

df = pd.read_csv('../outputs/SP500_V5_Features.csv')
target_col = 'Target_KAMA'

track_a_features = [
    'SP500_M1980_F6_Frac', 'SP500_M1980_F12_Frac', 'SP500_M1980_F24_Frac', 
    'SP500_M1980_VOL4_F6_Frac', 'Spread_A_F24_F6', 'Spread_A_F12_F6'
]

print(df.iloc[400:410][track_a_features].isna().sum())
