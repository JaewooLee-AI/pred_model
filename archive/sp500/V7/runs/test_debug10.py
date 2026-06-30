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

for i in range(start_a + initial_train_size, len(df), step_size):
    train_df = df.iloc[:i].dropna(subset=[target_col] + track_a_features)
    if len(train_df) < 50: continue
    
    test_end = min(i + step_size, len(df))
    test_df = df.iloc[i:test_end].dropna(subset=track_a_features)
    if len(test_df) == 0: continue
    
    X_train, y_train = train_df[track_a_features], train_df[target_col]
    spw_a = len(y_train[y_train == 0]) / len(y_train[y_train == 1]) if len(y_train[y_train == 1]) > 0 else 1.0
    model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, scale_pos_weight=spw_a, random_state=42)
    
    if len(y_train.unique()) > 1:
        model.fit(X_train, y_train)
        if i == start_a + initial_train_size:
            df.loc[train_df.index, 'Prob_A'] = model.predict_proba(X_train)[:, 1]
        df.loc[test_df.index, 'Prob_A'] = model.predict_proba(test_df[track_a_features])[:, 1]
    else:
        if i == start_a + initial_train_size:
            df.loc[train_df.index, 'Prob_A'] = y_train.iloc[0]
        df.loc[test_df.index, 'Prob_A'] = y_train.iloc[0]

df['Prob_B'] = np.nan
df['Meta_Prob'] = np.where(df['Prob_B'].isna(), df['Prob_A'], 0.3 * df['Prob_A'] + 0.7 * df['Prob_B'])
print("Meta_Prob min Date:", df.dropna(subset=['Meta_Prob'])['Date'].min())
