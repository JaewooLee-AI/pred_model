import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import f1_score, accuracy_score
import warnings
warnings.filterwarnings('ignore')

# 1. Load Data
df = pd.read_csv('/Users/jwlee/project/pred_model/V3/models/SP500_rebuilt_50rep.csv', index_col=0, parse_dates=True)

# 2. Target Generation (Triple Barrier)
def triple_barrier_labeling(df, price_col='SP500_Close', t_horizon=12, vol_window=20, pt_mult=2.0, sl_mult=2.0):
    prices = df[price_col].values
    returns = df[price_col].pct_change()
    volatility = returns.rolling(window=vol_window).std().values
    n = len(prices)
    labels = np.full(n, np.nan)
    for t in range(n):
        if pd.isna(prices[t]) or pd.isna(volatility[t]): continue
        p_t = prices[t]; vol_t = volatility[t]
        upper_barrier = p_t * (1 + vol_t * pt_mult)
        lower_barrier = p_t * (1 - vol_t * sl_mult)
        end_idx = min(t + t_horizon, n - 1)
        hit_label = np.nan
        for i in range(t + 1, end_idx + 1):
            if pd.isna(prices[i]): break
            p_i = prices[i]
            if p_i >= upper_barrier:
                hit_label = 1; break
            elif p_i <= lower_barrier:
                hit_label = 0; break
        if pd.isna(hit_label) and end_idx == t + t_horizon and not pd.isna(prices[end_idx]):
            hit_label = 2
        labels[t] = hit_label
    return labels

df['Target'] = triple_barrier_labeling(df, 'SP500_Close', 12, 20, 2.0, 2.0)

# 3. Create F12/F24 ONLY Derived Features
df['Spread_M1980_F24_F12'] = df['SP500_M1980_F24'] - df['SP500_M1980_F12']
df['Spread_M2000_F24_F12'] = df['SP500_M2000_F24'] - df['SP500_M2000_F12']
df['Spread_Consensus_F12'] = df['SP500_M2000_F12'] - df['SP500_M1980_F12']
df['Spread_Consensus_F24'] = df['SP500_M2000_F24'] - df['SP500_M1980_F24']

# Define ONLY F12/F24 related features (NO F6)
features = [
    'SP500_M1980_F12', 'SP500_M1980_F24', 
    'SP500_M2000_F12', 'SP500_M2000_F24',
    'Spread_M1980_F24_F12', 'Spread_M2000_F24_F12',
    'Spread_Consensus_F12', 'Spread_Consensus_F24'
]

# Ensure all exist
features = [f for f in features if f in df.columns]

# Fill NAs
df[features] = df[features].fillna(0)

# 4. Walk-Forward Validation (Expanding Window)
train_initial_size = 500  
step_size = 20            

valid_df = df.iloc[:-12].copy()
valid_df = valid_df.dropna(subset=['Target'])
valid_n = len(valid_df)

y_true_oos = []
y_pred_oos = []

for end_train_idx in range(train_initial_size, valid_n, step_size):
    test_start = end_train_idx
    test_end = min(end_train_idx + step_size, valid_n)
    if test_start >= test_end: break
    
    train_data = valid_df.iloc[:end_train_idx]
    test_data = valid_df.iloc[test_start:test_end]
    
    X_train = train_data[features].values
    y_train = train_data['Target'].values.astype(int)
    
    X_test = test_data[features].values
    y_test = test_data['Target'].values.astype(int)
    
    if len(np.unique(y_train)) < 2: continue
    
    model = xgb.XGBClassifier(
        objective='multi:softprob', num_class=3, n_estimators=50, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    y_true_oos.extend(y_test)
    y_pred_oos.extend(preds)

if len(y_true_oos) > 0:
    f1 = f1_score(y_true_oos, y_pred_oos, average='macro')
    acc = accuracy_score(y_true_oos, y_pred_oos)
    print(f'--- 순수 F12/F24 및 파생변수 전용 검증 결과 (OOS) ---')
    print(f'OOS 예측 정확도 (Accuracy): {acc*100:.2f}%')
    print(f'OOS F1-Score (Macro): {f1*100:.2f}%')
else:
    print('Error: No valid OOS predictions generated.')

# 5. Predict the final 12 future weeks
X_full_train = valid_df[features].values
y_full_train = valid_df['Target'].values.astype(int)

final_model = xgb.XGBClassifier(
    objective='multi:softprob', num_class=3, n_estimators=100, max_depth=3, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
)
final_model.fit(X_full_train, y_full_train)

future_df = df.iloc[-12:].copy()
X_future = future_df[features].values
future_preds = final_model.predict(X_future)
future_probs = final_model.predict_proba(X_future)

print('\n--- 미래 구간 (최근 12주) 순수 F12/F24 예측 결과 ---')
for i, (idx, row) in enumerate(future_df.iterrows()):
    p_bull = future_probs[i][1] * 100
    p_bear = future_probs[i][0] * 100
    p_side = future_probs[i][2] * 100
    pred_label = 'Bull(상승)' if future_preds[i] == 1 else 'Bear(하락)' if future_preds[i] == 0 else 'Sideways(횡보)'
    print(f"[{idx.strftime('%Y-%m-%d')}] 예측: {pred_label} (Bull: {p_bull:.1f}%, Bear: {p_bear:.1f}%, Side: {p_side:.1f}%)")
