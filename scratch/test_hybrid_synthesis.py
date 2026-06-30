import os
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import xgboost as xgb
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import warnings
warnings.filterwarnings('ignore')

def align_to_friday(date_series):
    diff = date_series.dt.weekday - 4
    diff = np.where(diff > 3, diff - 7, diff)
    diff = np.where(diff < -3, diff + 7, diff)
    return date_series - pd.to_timedelta(diff, unit='D')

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
    filled_series = df[target_col].copy()
    filled_series.loc[missing_mask] = y_pred
    return filled_series

def triple_barrier_meta_labeling(df, price_col='SP500_Close', side_col='Primary_Side', t_horizon=12, pt_mult=2.0, sl_mult=2.0):
    prices = df[price_col].values
    sides = df[side_col].values
    volatility = df['Rolling_Vol_20'].values
    
    n = len(prices)
    meta_labels = np.full(n, np.nan)
    
    for t in range(n):
        if pd.isna(prices[t]) or pd.isna(volatility[t]) or pd.isna(sides[t]):
            continue
            
        p_t = prices[t]
        vol_t = volatility[t]
        side = sides[t] # 1 or -1
        
        upper_barrier = p_t * (1 + vol_t * pt_mult)
        lower_barrier = p_t * (1 - vol_t * sl_mult)
        
        end_idx = min(t + t_horizon, n - 1)
        success = 0
        
        for i in range(t + 1, end_idx + 1):
            if pd.isna(prices[i]):
                break
                
            p_i = prices[i]
            
            if p_i >= upper_barrier:
                if side == 1: success = 1
                else: success = 0
                break
            elif p_i <= lower_barrier:
                if side == -1: success = 1
                else: success = 0
                break
                
        meta_labels[t] = success
    return meta_labels

def main():
    # Load backcasted baseline data
    df = pd.read_csv('SP500/V16_Strict_OOS/outputs/sp500_v16_backcasted.csv', index_col='Date', parse_dates=True)
    
    # Load SP500_PRED.csv
    pred_df = pd.read_csv('SP500/SP500_PRED.csv')
    pred_df['Date'] = pd.to_datetime(pred_df['Date'].astype(str).str.replace('.', '-'))
    pred_df = pred_df.rename(columns={'Close': 'External_PRED'})
    
    pred_df['Date'] = align_to_friday(pred_df['Date'])
    pred_df = pred_df.groupby('Date')['External_PRED'].mean().reset_index()
    pred_df = pred_df.set_index('Date')
    
    # Merge PRED model
    df = df.join(pred_df, how='left')
    
    # Backcast External_PRED
    df['External_PRED'] = backcast_feature(df, 'External_PRED', ['SP500_Close'])
    
    # Compute PRED slope and acceleration (over 4 weeks)
    df['PRED_Slope'] = df['External_PRED'].diff(4)
    df['PRED_Accel'] = df['PRED_Slope'].diff(4)
    
    # Compute standard V16 features
    df['KAMA_10'] = compute_kama(df['SP500_Close'], n=10)
    df['Spread_M1980_F24_F12'] = df['SP500_M1980_F24'] - df['SP500_M1980_F12']
    df['Spread_M2000_F24_F12'] = df['SP500_M2000_F24'] - df['SP500_M2000_F12']
    df['Spread_Consensus_F12'] = df['SP500_M2000_F12'] - df['SP500_M1980_F12']
    df['Spread_Consensus_F24'] = df['SP500_M2000_F24'] - df['SP500_M1980_F24']
    returns = df['SP500_Close'].pct_change()
    df['Rolling_Vol_20'] = returns.rolling(window=20).std()
    df['Dist_KAMA'] = (df['SP500_Close'] / df['KAMA_10']) - 1
    df['Time_Index'] = np.arange(len(df))
    
    # Define primary model features (add External_PRED, PRED_Slope, PRED_Accel)
    features = [
        'Time_Index',
        'SP500_M1980_F12', 'SP500_M1980_F24',
        'SP500_M2000_F12', 'SP500_M2000_F24',
        'Spread_M1980_F24_F12', 'Spread_M2000_F24_F12',
        'Spread_Consensus_F12', 'Spread_Consensus_F24',
        'Dist_KAMA',
        'External_PRED', 'PRED_Slope', 'PRED_Accel'
    ]
    
    # Train hybrid primary model
    target_col = 'SP500_Close'
    train_mask = df[target_col].notna() & df[features].notna().all(axis=1)
    
    X_train = df.loc[train_mask, features]
    y_train = df.loc[train_mask, target_col]
    X_all = df[features].ffill().fillna(0)
    
    base_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    base_model.fit(X_train, y_train)
    base_pred_train = base_model.predict(X_train)
    residuals = y_train - base_pred_train
    
    xgb_model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1)
    xgb_model.fit(X_train, residuals)
    
    base_pred_all = base_model.predict(X_all)
    residual_pred_all = xgb_model.predict(X_all)
    df['V16_Predicted_Close'] = base_pred_all + residual_pred_all
    df['Primary_Side'] = np.where(df['V16_Predicted_Close'].diff() > 0, 1, -1)
    
    # Meta labeling
    df['Meta_Target'] = triple_barrier_meta_labeling(df, 'SP500_Close', 'Primary_Side', 12, 2.0, 2.0)
    
    # Meta features (with PRED features)
    meta_features = [
        'SP500_M1980_F12', 'SP500_M1980_F24',
        'SP500_M2000_F12', 'SP500_M2000_F24',
        'Spread_M1980_F24_F12', 'Spread_M2000_F24_F12',
        'Spread_Consensus_F12', 'Spread_Consensus_F24',
        'Dist_KAMA',
        'External_PRED', 'PRED_Slope', 'PRED_Accel'
    ]
    
    df[meta_features] = df[meta_features].ffill().fillna(0)
    
    meta_train_mask = df['Meta_Target'].notna()
    X_meta_train = df.loc[meta_train_mask, meta_features]
    y_meta_train = df.loc[meta_train_mask, 'Meta_Target']
    
    meta_model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, n_jobs=-1)
    meta_model.fit(X_meta_train, y_meta_train)
    
    df['Meta_Probability'] = meta_model.predict_proba(df[meta_features])[:, 1]
    
    # Optimize threshold
    best_threshold = 0.5
    best_f1 = -1
    y_true_train = y_meta_train.values
    probs_train = df.loc[meta_train_mask, 'Meta_Probability'].values
    
    for t in np.arange(0.40, 0.91, 0.01):
        y_pred_temp = (probs_train >= t).astype(int)
        score = f1_score(y_true_train, y_pred_temp, pos_label=1, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = t
            
    print(f"Synthesis Optimized Threshold: {best_threshold:.2f}")
    print(f"Synthesis Historical In-Sample F1-Score: {best_f1*100:.2f}%")
    
    # Evaluate Precision/Recall
    y_pred = (probs_train >= best_threshold).astype(int)
    acc = accuracy_score(y_true_train, y_pred)
    prec = precision_score(y_true_train, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true_train, y_pred, pos_label=1, zero_division=0)
    
    print(f"Synthesis In-Sample Accuracy: {acc*100:.2f}%")
    print(f"Synthesis In-Sample Precision: {prec*100:.2f}%")
    print(f"Synthesis In-Sample Recall: {rec*100:.2f}%")
    
    # Print future predictions (recent 10 weeks)
    future_df = df[df[target_col].isna()]
    print("\nFuture predictions with synthesis:")
    print(future_df[['V16_Predicted_Close', 'Primary_Side', 'Meta_Probability']].tail(10))

if __name__ == '__main__':
    main()
