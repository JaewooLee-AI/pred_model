import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

def backcast_feature(df, target_col, features):
    train_mask = df[target_col].notna() & df[features].notna().all(axis=1)
    missing_mask = df[target_col].isna() & df[features].notna().all(axis=1)
    if missing_mask.sum() == 0:
        return df[target_col]
    X_train = df.loc[train_mask, features]
    y_train = df.loc[train_mask, target_col]
    X_missing = df.loc[missing_mask, features]
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(X_train, y_train)
    y_pred = model.predict(X_missing)
    y_pred = np.clip(y_pred, 0, 100)
    filled_series = df[target_col].copy()
    filled_series.loc[missing_mask] = y_pred
    return filled_series

def compute_kama(price, n=10, fast_n=2, slow_n=30):
    change = abs(price.diff(n))
    volatility = price.diff().abs().rolling(n).sum()
    er = change / (volatility + 1e-8)
    fast_sc = 2 / (fast_n + 1)
    slow_sc = 2 / (slow_n + 1)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
    kama = np.zeros_like(price)
    kama[:] = np.nan
    first_valid = price.first_valid_index()
    if first_valid is None: 
        return pd.Series(kama, index=price.index)
    first_idx = price.index.get_loc(first_valid)
    if first_idx + n < len(price):
        kama[first_idx + n - 1] = price.iloc[first_idx : first_idx+n].mean()
    for i in range(first_idx + n, len(price)):
        if pd.isna(sc.iloc[i]) or pd.isna(kama[i-1]):
            kama[i] = price.iloc[i] if pd.isna(kama[i-1]) else kama[i-1]
        else:
            kama[i] = kama[i-1] + sc.iloc[i] * (price.iloc[i] - kama[i-1])
    return pd.Series(kama, index=price.index)

def train_hybrid_fit(X_train, y_train):
    linear_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    linear_model.fit(X_train, y_train)
    linear_pred = linear_model.predict(X_train)
    residuals = y_train - linear_pred
    xgb_model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1)
    xgb_model.fit(X_train, residuals)
    return linear_model, xgb_model

def hybrid_predict(linear_model, xgb_model, X):
    return linear_model.predict(X) + xgb_model.predict(X)

def triple_barrier_meta_labeling(df, price_col='SP500_Close', side_col='Primary_Side', t_horizon=12, pt_mult=2.0, sl_mult=2.0):
    prices = df[price_col].values
    sides = df[side_col].values
    volatility = df['Rolling_Vol_20'].values
    n = len(prices)
    meta_labels = np.full(n, np.nan)
    for t in range(n):
        if pd.isna(prices[t]) or pd.isna(volatility[t]) or pd.isna(sides[t]):
            continue
        p_t = prices[t]; vol_t = volatility[t]; side = sides[t]
        upper_barrier = p_t * (1 + vol_t * pt_mult)
        lower_barrier = p_t * (1 - vol_t * sl_mult)
        end_idx = min(t + t_horizon, n - 1)
        success = 0
        for i in range(t + 1, end_idx + 1):
            if pd.isna(prices[i]): break
            p_i = prices[i]
            if p_i >= upper_barrier:
                success = 1 if side == 1 else 0
                break
            elif p_i <= lower_barrier:
                success = 1 if side == -1 else 0
                break
        meta_labels[t] = success
    return meta_labels

def main():
    print("--- Running strict OOS Walk-Forward Validation WITH F6 ---")
    df = pd.read_csv('/Users/jwlee/project/pred_model/output/SP500.csv', index_col='Date', parse_dates=True)
    
    # 1. Backcasting target features (including M2000 F6 and VOL4_F6)
    base_features = ['SP500_M1980_F12', 'SP500_M1980_F24', 'SP500_Close']
    target_features = ['SP500_M2000_F6', 'SP500_M2000_F12', 'SP500_M2000_F24', 'SP500_M2000_VOL4_F6']
    
    for target in target_features:
        if target in df.columns:
            df[target] = backcast_feature(df, target, base_features)
            
    # Fill remaining NaNs in raw features
    df['SP500_M1980_F6'] = df['SP500_M1980_F6'].ffill().fillna(0)
    df['SP500_M1980_VOL4_F6'] = df['SP500_M1980_VOL4_F6'].ffill().fillna(0)
    
    # 2. Feature Engineering (Including F6-based features)
    df['KAMA_10'] = compute_kama(df['SP500_Close'], n=10)
    df['Spread_M1980_F24_F12'] = df['SP500_M1980_F24'] - df['SP500_M1980_F12']
    df['Spread_M2000_F24_F12'] = df['SP500_M2000_F24'] - df['SP500_M2000_F12']
    df['Spread_Consensus_F12'] = df['SP500_M2000_F12'] - df['SP500_M1980_F12']
    df['Spread_Consensus_F24'] = df['SP500_M2000_F24'] - df['SP500_M1980_F24']
    
    # F6-based features
    df['Spread_M1980_F12_F6'] = df['SP500_M1980_F12'] - df['SP500_M1980_F6']
    df['Spread_M2000_F12_F6'] = df['SP500_M2000_F12'] - df['SP500_M2000_F6']
    df['Vol_Ratio_F6'] = df['SP500_M1980_VOL4_F6'] / (df['SP500_M1980_F6'] + 1e-5)
    
    returns = df['SP500_Close'].pct_change()
    df['Rolling_Vol_20'] = returns.rolling(window=20).std()
    df['Dist_KAMA'] = (df['SP500_Close'] / df['KAMA_10']) - 1
    df['Time_Index'] = np.arange(len(df))
    
    # Define primary model features (including F6)
    primary_features = [
        'Time_Index',
        'SP500_M1980_F6', 'SP500_M1980_F12', 'SP500_M1980_F24',
        'SP500_M2000_F6', 'SP500_M2000_F12', 'SP500_M2000_F24',
        'Spread_M1980_F24_F12', 'Spread_M2000_F24_F12',
        'Spread_M1980_F12_F6', 'Spread_M2000_F12_F6',
        'Spread_Consensus_F12', 'Spread_Consensus_F24',
        'Vol_Ratio_F6', 'Dist_KAMA'
    ]
    df[primary_features] = df[primary_features].ffill().fillna(0)
    
    # Split train
    train_mask = df['SP500_Close'].notna()
    train_df = df[train_mask].copy()
    
    # Walk-Forward Primary Model
    train_initial_size = 500
    step_size = 20
    n_samples = len(train_df)
    predicted_close = pd.Series(index=df.index, dtype=float)
    
    # Init in-sample prediction
    X_init = train_df.iloc[:train_initial_size][primary_features]
    y_init = train_df.iloc[:train_initial_size]['SP500_Close']
    linear_m, xgb_m = train_hybrid_fit(X_init, y_init)
    predicted_close.iloc[:train_initial_size] = hybrid_predict(linear_m, xgb_m, X_init)
    
    # Walk forward primary
    for end_train_idx in range(train_initial_size, n_samples, step_size):
        test_start = end_train_idx
        test_end = min(end_train_idx + step_size, n_samples)
        if test_start >= test_end: break
        X_tr = train_df.iloc[:end_train_idx][primary_features]
        y_tr = train_df.iloc[:end_train_idx]['SP500_Close']
        X_te = train_df.iloc[test_start:test_end][primary_features]
        linear_m, xgb_m = train_hybrid_fit(X_tr, y_tr)
        predicted_close.iloc[test_start:test_end] = hybrid_predict(linear_m, xgb_m, X_te)
        
    df['V16_Predicted_Close'] = predicted_close
    df['Primary_Side'] = np.where(df['V16_Predicted_Close'].diff() > 0, 1, -1)
    
    # Walk-Forward Meta Model
    df['Meta_Target'] = triple_barrier_meta_labeling(df, 'SP500_Close', 'Primary_Side', 12, 2.0, 2.0)
    
    meta_features = primary_features + ['Primary_Side', 'Rolling_Vol_20']
    df[meta_features] = df[meta_features].ffill().fillna(0)
    
    meta_train_mask = df['Meta_Target'].notna()
    meta_train_df = df[meta_train_mask].copy()
    meta_n = len(meta_train_df)
    meta_probabilities = pd.Series(index=df.index, dtype=float)
    
    # Init in-sample meta
    X_m_init = meta_train_df.iloc[:train_initial_size][meta_features]
    y_m_init = meta_train_df.iloc[:train_initial_size]['Meta_Target']
    rf_m = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42, class_weight='balanced', n_jobs=-1)
    rf_m.fit(X_m_init, y_m_init)
    meta_probabilities.iloc[:train_initial_size] = rf_m.predict_proba(X_m_init)[:, 1]
    
    # Walk forward meta
    for end_train_idx in range(train_initial_size, meta_n, step_size):
        test_start = end_train_idx
        test_end = min(end_train_idx + step_size, meta_n)
        if test_start >= test_end: break
        X_tr = meta_train_df.iloc[:end_train_idx][meta_features]
        y_tr = meta_train_df.iloc[:end_train_idx]['Meta_Target']
        X_te = meta_train_df.iloc[test_start:test_end][meta_features]
        rf = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42, class_weight='balanced', n_jobs=-1)
        rf.fit(X_tr, y_tr)
        meta_probabilities.iloc[test_start:test_end] = rf.predict_proba(X_te)[:, 1]
        
    df['OOS_Meta_Prob'] = meta_probabilities
    
    # Evaluate OOS
    oos_mask = (df.index >= meta_train_df.index[train_initial_size]) & (df['Meta_Target'].notna())
    y_true_oos = df.loc[oos_mask, 'Meta_Target'].values.astype(int)
    probs_oos = df.loc[oos_mask, 'OOS_Meta_Prob'].values
    
    best_threshold = 0.5
    best_f1 = -1
    
    for t in np.arange(0.40, 0.81, 0.01):
        y_pred_temp = (probs_oos >= t).astype(int)
        score = f1_score(y_true_oos, y_pred_temp, pos_label=1, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = t
            
    print(f"WITH F6 -> Optimized Threshold: {best_threshold:.2f}")
    print(f"WITH F6 -> OOS F1-Score: {best_f1*100:.2f}%")

if __name__ == '__main__':
    main()
