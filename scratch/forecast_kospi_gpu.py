import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings('ignore')

# 1. Kaufman's Adaptive Moving Average (KAMA)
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

# 2. Triple Barrier Meta-Labeling
def triple_barrier_meta_labeling(df, price_col='KOSPI_Close', side_col='Primary_Side', t_horizon=12, pt_mult=2.0, sl_mult=2.0):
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
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    gpu_path = os.path.join(base_dir, 'data', 'rebuilt', 'KOSPI_M1980.csv')
    
    df = pd.read_csv(gpu_path, index_col='Date', parse_dates=True).sort_index()
    
    # Establish actual close prices end at 2026-05-21
    # Ensure any values after that are NaN to represent future dates
    df.loc[df.index > '2026-05-21', 'KOSPI_Close'] = np.nan
    
    # Compute KAMA and Dist_KAMA
    df['KAMA_10'] = compute_kama(df['KOSPI_Close'], n=10)
    df['Dist_KAMA'] = (df['KOSPI_Close'] / df['KAMA_10']) - 1
    
    # Compute Spread and Time_Index
    df['Spread_M1980_F24_F12'] = df['KOSPI_M1980_F24'] - df['KOSPI_M1980_F12']
    df['Time_Index'] = np.arange(len(df))
    
    features = [
        'Time_Index',
        'KOSPI_M1980_F12', 'KOSPI_M1980_F24',
        'Spread_M1980_F24_F12',
        'Dist_KAMA'
    ]
    
    # --- Hybrid Trend-Residual Model ---
    # Training mask: rows where actual close is available
    train_mask = (df.index <= '2026-05-21') & df['KOSPI_Close'].notna() & df[features].notna().all(axis=1)
    
    X_train = df.loc[train_mask, features]
    y_train = df.loc[train_mask, 'KOSPI_Close']
    
    print(f"Training KOSPI Hybrid Model on {len(X_train)} historical weeks...")
    
    base_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    base_model.fit(X_train, y_train)
    base_pred_train = base_model.predict(X_train)
    
    residuals = y_train - base_pred_train
    
    xgb_model = xgb.XGBRegressor(
        n_estimators=100, 
        max_depth=4, 
        learning_rate=0.05, 
        random_state=42,
        n_jobs=-1
    )
    xgb_model.fit(X_train, residuals)
    
    # Predict for all dates
    X_all_filled = df[features].ffill().fillna(0)
    base_pred_all = base_model.predict(X_all_filled)
    residual_pred_all = xgb_model.predict(X_all_filled)
    df['V16_Predicted_Close'] = base_pred_all + residual_pred_all
    df['Primary_Side'] = np.where(df['V16_Predicted_Close'].diff() > 0, 1, -1)
    
    # --- Meta Labeling Classifier ---
    df['Rolling_Vol_20'] = df['KOSPI_Close'].pct_change().rolling(window=20).std()
    
    df['Meta_Target'] = triple_barrier_meta_labeling(
        df, 
        price_col='KOSPI_Close', 
        side_col='Primary_Side',
        t_horizon=12, 
        pt_mult=2.0, 
        sl_mult=2.0
    )
    
    df[features] = df[features].ffill().fillna(0)
    
    train_mask_meta = df['Meta_Target'].notna()
    X_train_meta = df.loc[train_mask_meta, features]
    y_train_meta = df.loc[train_mask_meta, 'Meta_Target']
    
    print(f"Training KOSPI Meta Model on {len(X_train_meta)} weeks...")
    
    meta_model = xgb.XGBClassifier(
        n_estimators=100, 
        max_depth=3, 
        learning_rate=0.05, 
        random_state=42,
        n_jobs=-1,
        eval_metric='logloss'
    )
    meta_model.fit(X_train_meta, y_train_meta)
    
    X_all_filled_meta = df[features]
    df['Meta_Probability'] = meta_model.predict_proba(X_all_filled_meta)[:, 1]
    
    # Optimize threshold
    best_threshold = 0.5
    best_f1 = -1
    y_true_train = y_train_meta.values
    probs_train = df.loc[train_mask_meta, 'Meta_Probability'].values
    
    for t in np.arange(0.40, 0.91, 0.01):
        y_pred_temp = (probs_train >= t).astype(int)
        score = f1_score(y_true_train, y_pred_temp, pos_label=1, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = t
            
    print(f"Optimized Meta Threshold: {best_threshold:.2f} (In-Sample F1: {best_f1*100:.2f}%)")
    
    df['Final_Signal'] = np.where(df['Meta_Probability'] >= best_threshold, df['Primary_Side'], 0)
    
    # Filter target forecasting period (2026-H2 to 2027-H1)
    # The max date in KOSPI_M1980.csv is 2027-05-07
    future_start = '2026-07-03'
    future_end = '2027-05-07'
    
    forecast_df = df.loc[future_start:future_end, [
        'V16_Predicted_Close', 
        'Primary_Side', 
        'Meta_Probability', 
        'Final_Signal',
        'KOSPI_M1980_F12',
        'KOSPI_M1980_F24'
    ]]
    
    out_csv = os.path.join(base_dir, 'scratch', 'kospi_gpu_forecast.csv')
    forecast_df.to_csv(out_csv)
    print(f"Saved KOSPI GPU forecast to {out_csv}")
    
    # Display the results
    print("\n==================================================")
    print(f"   KOSPI GPU FORECAST FOR {future_start} TO {future_end}")
    print("==================================================")
    pd.set_option('display.max_rows', 100)
    print(forecast_df.to_string())

if __name__ == '__main__':
    main()
