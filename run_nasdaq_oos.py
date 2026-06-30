import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import warnings
warnings.filterwarnings('ignore')

def compute_kama(price, n=10, fast_n=2, slow_n=30):
    change = abs(price.diff(n))
    volatility = price.diff().abs().rolling(n).sum()
    er = change / (volatility + 1e-8)
    fast_sc = 2 / (fast_n + 1)
    slow_sc = 2 / (slow_n + 1)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
    kama = np.zeros_like(price, dtype=float)
    kama[:] = np.nan
    first_valid = price.first_valid_index()
    if first_valid is None: return pd.Series(kama, index=price.index)
    first_idx = price.index.get_loc(first_valid)
    if first_idx + n < len(price):
        kama[first_idx + n - 1] = price.iloc[first_idx : first_idx+n].mean()
    for i in range(first_idx + n, len(price)):
        if pd.isna(sc.iloc[i]) or pd.isna(kama[i-1]):
            kama[i] = price.iloc[i] if pd.isna(kama[i-1]) else kama[i-1]
        else:
            kama[i] = kama[i-1] + sc.iloc[i] * (price.iloc[i] - kama[i-1])
    return pd.Series(kama, index=price.index)

csv_path = '/Users/jwlee/project/pred_model/data/rebuilt/NASDAQ.csv'
df = pd.read_csv(csv_path, index_col='Date', parse_dates=True).sort_index()
asset = 'NASDAQ'

print(f"Starting {asset} OOS Backtest...")

m2000_cols = [f'{asset}_M2000_F12', f'{asset}_M2000_F24']
m1980_cols = [f'{asset}_M1980_F12', f'{asset}_M1980_F24']

for target in m2000_cols:
    missing_mask = df[target].isna() & df[m1980_cols].notna().all(axis=1) & df[f'{asset}_Close'].notna()
    train_mask = df[target].notna() & df[m1980_cols].notna().all(axis=1) & df[f'{asset}_Close'].notna()
    if missing_mask.sum() > 0:
        X_train = df.loc[train_mask, m1980_cols + [f'{asset}_Close']]
        y_train = df.loc[train_mask, target]
        X_missing = df.loc[missing_mask, m1980_cols + [f'{asset}_Close']]
        model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        model.fit(X_train, y_train)
        df.loc[missing_mask, target] = np.clip(model.predict(X_missing), 0, 100)

df['Consensus_F12'] = (df[f'{asset}_M1980_F12'] + df[f'{asset}_M2000_F12']) / 2.0
df['Consensus_F24'] = (df[f'{asset}_M1980_F24'] + df[f'{asset}_M2000_F24']) / 2.0
df['Regime_Spread_F12'] = df[f'{asset}_M1980_F12'] - df[f'{asset}_M2000_F12']
df['Regime_Spread_F24'] = df[f'{asset}_M1980_F24'] - df[f'{asset}_M2000_F24']
df['Term_Spread'] = df['Consensus_F24'] - df['Consensus_F12']
df['Velocity_Consensus_F12'] = df['Consensus_F12'] - df['Consensus_F12'].shift(4)
df['Bull_Agreement_F12'] = np.minimum(df[f'{asset}_M1980_F12'], df[f'{asset}_M2000_F12'])

macro_features = ['Consensus_F12', 'Consensus_F24', 'Regime_Spread_F12', 'Regime_Spread_F24', 'Term_Spread', 'Velocity_Consensus_F12', 'Bull_Agreement_F12']

df['KAMA_10'] = compute_kama(df[f'{asset}_Close'], n=10)
df['Dist_KAMA'] = (df[f'{asset}_Close'] / df['KAMA_10']) - 1
df['Rolling_Vol_20'] = df[f'{asset}_Close'].pct_change().rolling(window=20).std()
tech_features = ['Dist_KAMA', 'Rolling_Vol_20']
all_features = macro_features + tech_features

valid_mask = df[f'{asset}_Close'].notna() & df[all_features].notna().all(axis=1)

oos_start_date = pd.to_datetime('2006-01-01')
oos_end_date = pd.to_datetime('2025-06-01')
step_weeks = 4
future_steps = 50

current_date = oos_start_date
results = []

while current_date <= oos_end_date:
    train_idx = df.index[(df.index <= current_date) & valid_mask]
    if len(train_idx) < 100:
        current_date += pd.Timedelta(weeks=step_weeks)
        continue
        
    X_train_macro = df.loc[train_idx, macro_features]
    X_train_all = df.loc[train_idx, all_features]
    y_train = df.loc[train_idx, f'{asset}_Close']
    
    macro_base = make_pipeline(StandardScaler(), xgb.XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42))
    macro_base.fit(X_train_macro, y_train)
    
    primary_model = make_pipeline(StandardScaler(), xgb.XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42))
    primary_model.fit(X_train_all, y_train)
    
    future_idx = df.index[(df.index > current_date) & valid_mask][:future_steps]
    if len(future_idx) < 10: break
        
    forecast_close = df[f'{asset}_Close'].copy()
    for t in future_idx:
        X_macro_t = df.loc[[t], macro_features].ffill().fillna(0)
        temp_close = macro_base.predict(X_macro_t)[0]
        forecast_close.loc[t] = temp_close
        
        temp_kama = compute_kama(forecast_close.loc[:t], n=10)
        dist_kama_t = (forecast_close.loc[t] / temp_kama.loc[t]) - 1
        vol_t = forecast_close.loc[:t].pct_change().rolling(20).std().loc[t]
        
        X_all_t = pd.DataFrame([X_macro_t.iloc[0].tolist() + [dist_kama_t, vol_t]], columns=all_features, index=[t])
        final_close = primary_model.predict(X_all_t)[0]
        forecast_close.loc[t] = final_close
        
    start_val = df.loc[train_idx[-1], f'{asset}_Close']
    pred_vals = forecast_close.loc[future_idx]
    true_vals = df.loc[future_idx, f'{asset}_Close']
    
    true_ret = float((true_vals.iloc[-1] / start_val) - 1)
    pred_ret = float((pred_vals.iloc[-1] / start_val) - 1)
    true_max_dd = float((true_vals.min() / start_val) - 1)
    pred_max_dd = float((pred_vals.min() / start_val) - 1)
    
    results.append({
        'Date': current_date.strftime('%Y-%m-%d'),
        'True_Return': true_ret,
        'Pred_Return': pred_ret,
        'True_Max_DD': true_max_dd,
        'Pred_Max_DD': pred_max_dd
    })
    
    if len(results) % 20 == 0:
        print(f"Processed up to {current_date.strftime('%Y-%m-%d')}")
        
    current_date += pd.Timedelta(weeks=step_weeks)

res_df = pd.DataFrame(results)
acc = ((res_df['True_Return'] > 0) == (res_df['Pred_Return'] > 0)).mean()
crashes = res_df[res_df['True_Max_DD'] < -0.15]
crash_pred = crashes[crashes['Pred_Max_DD'] < -0.05]

corr = np.corrcoef(res_df['True_Return'], res_df['Pred_Return'])[0,1]

print(f"\n--- OOS Evaluation for {asset} (2006 to 2025, 4-week steps) ---")
print(f"Total OOS periods: {len(res_df)}")
print(f"Directional Accuracy (50 weeks): {acc:.2%}")
print(f"Average Trajectory Correlation: {corr:.3f}")
if len(crashes) > 0:
    print(f"Crash Capture Rate (True DD < -15% and Pred DD < -5%): {len(crash_pred)} / {len(crashes)} ({(len(crash_pred)/len(crashes)):.2%})")
else:
    print("No severe crashes (-15%+) found in True Return periods.")
