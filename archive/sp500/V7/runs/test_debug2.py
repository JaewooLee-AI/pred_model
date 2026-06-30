import pandas as pd
import numpy as np
import xgboost as xgb

df = pd.read_csv('../outputs/SP500_V5_Features.csv')
df['Date'] = pd.to_datetime(df['Date'])
target_col = 'Target_KAMA'

track_a_features = [
    'SP500_M1980_F6_Frac', 'SP500_M1980_F12_Frac', 'SP500_M1980_F24_Frac', 
    'SP500_M1980_VOL4_F6_Frac', 'Spread_A_F24_F6', 'Spread_A_F12_F6'
]

df['Prob_A'] = np.nan
initial_train_size = 200
step_size = 10

valid_a_idx = df.dropna(subset=[target_col] + track_a_features).index
start_a = valid_a_idx[0]
print("start_a:", start_a, "date:", df.loc[start_a, 'Date'])

for i in range(start_a + initial_train_size, len(df), step_size):
    train_df = df.iloc[:i].dropna(subset=[target_col] + track_a_features)
    test_end = min(i + step_size, len(df))
    test_df = df.iloc[i:test_end].dropna(subset=track_a_features)
    
    if i == start_a + initial_train_size:
        print("First i:", i, "train_df len:", len(train_df), "test_df len:", len(test_df))
        print("train_df first date:", train_df['Date'].min(), "last date:", train_df['Date'].max())
        
        # JUST DUMMY ASSIGN TO PROB_A
        df.loc[train_df.index, 'Prob_A'] = 0.5
    
    df.loc[test_df.index, 'Prob_A'] = 0.6

print("Prob_A not nan count:", len(df.dropna(subset=['Prob_A'])))
print("Prob_A min date:", df.dropna(subset=['Prob_A'])['Date'].min())
