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

features = ['SP500_M1980_F12', 'SP500_M1980_F24', 'SP500_M2000_F12', 'SP500_M2000_F24', 'SP500_M1980_F6']
features = [f for f in features if f in df.columns]

# Drop rows where features are entirely NaN (start of dataset)
df = df.dropna(subset=features)

# 3. Walk-Forward Validation (Expanding Window)
train_initial_size = 500  # Start with 500 weeks
step_size = 20            # Retrain every 20 weeks

n_samples = len(df)
# Valid targets are up to n_samples - 12
valid_df = df.iloc[:-12].copy()
valid_df = valid_df.dropna(subset=['Target'])
valid_n = len(valid_df)

y_true_oos = []
y_pred_oos = []

for end_train_idx in range(train_initial_size, valid_n, step_size):
    test_start = end_train_idx
    test_end = min(end_train_idx + step_size, valid_n)
    
    train_data = valid_df.iloc[:end_train_idx]
    test_data = valid_df.iloc[test_start:test_end]
    
    X_train = train_data[features].fillna(0)
    y_train = train_data['Target'].astype(int)
    
    X_test = test_data[features].fillna(0)
    y_test = test_data['Target'].astype(int)
    
    model = xgb.XGBClassifier(
        objective='multi:softprob', num_class=3, n_estimators=50, max_depth=3, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    y_true_oos.extend(y_test.values)
    y_pred_oos.extend(preds)

f1 = f1_score(y_true_oos, y_pred_oos, average='macro')
acc = accuracy_score(y_true_oos, y_pred_oos)

print(f"--- 진정한 Out-of-Sample 검증 결과 (과거 백테스트) ---")
print(f"OOS Accuracy: {acc*100:.2f}%")
print(f"OOS F1-Score (Macro): {f1*100:.2f}%")

# 4. Predict the final 12 future weeks
X_full_train = valid_df[features].fillna(0)
y_full_train = valid_df['Target'].astype(int)

final_model = xgb.XGBClassifier(
    objective='multi:softprob', num_class=3, n_estimators=100, max_depth=3, learning_rate=0.05,
    subsample=0.8, colsample_bytree=0.8, random_state=42, n_jobs=-1
)
final_model.fit(X_full_train, y_full_train)

future_df = df.iloc[-12:].copy()
X_future = future_df[features].fillna(0)
future_preds = final_model.predict(X_future)
future_probs = final_model.predict_proba(X_future)

print("\n--- 미래 구간 (최근 12주) 진짜 예측 결과 ---")
for i, (idx, row) in enumerate(future_df.iterrows()):
    p_bull = future_probs[i][1] * 100
    p_bear = future_probs[i][0] * 100
    p_side = future_probs[i][2] * 100
    pred_label = "Bull(상승)" if future_preds[i] == 1 else "Bear(하락)" if future_preds[i] == 0 else "Sideways(횡보)"
    print(f"[{idx.strftime('%Y-%m-%d')}] 예측: {pred_label} (Bull: {p_bull:.1f}%, Bear: {p_bear:.1f}%, Side: {p_side:.1f}%)")
