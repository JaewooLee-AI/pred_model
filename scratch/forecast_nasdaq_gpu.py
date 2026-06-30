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
def triple_barrier_meta_labeling(df, price_col='NASDAQ_Close', side_col='Primary_Side', t_horizon=12, pt_mult=2.0, sl_mult=2.0):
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
    gpu_path = os.path.join(base_dir, 'data', 'rebuilt', 'NASDAQ_M1980.csv')
    cpu_path = os.path.join(base_dir, 'data', 'rebuilt', 'NASDAQ.csv')
    
    df_main = pd.read_csv(cpu_path, index_col='Date', parse_dates=True).sort_index()
    df = pd.read_csv(gpu_path, index_col='Date', parse_dates=True).sort_index()
    
    # Align the actual close prices (from NASDAQ.csv CPU dataset which is updated)
    close_prices = df_main['NASDAQ_Close'].copy()
    close_prices.loc[close_prices.index > '2026-06-18'] = np.nan
    df['NASDAQ_Close'] = close_prices
    
    # Compute KAMA and Dist_KAMA
    df['KAMA_10'] = compute_kama(df['NASDAQ_Close'], n=10)
    df['Dist_KAMA'] = (df['NASDAQ_Close'] / df['KAMA_10']) - 1
    
    # Compute Spread and Time_Index
    df['Spread_M1980_F24_F12'] = df['NASDAQ_M1980_F24'] - df['NASDAQ_M1980_F12']
    df['Time_Index'] = np.arange(len(df))
    
    features = [
        'Time_Index',
        'NASDAQ_M1980_F12', 'NASDAQ_M1980_F24',
        'Spread_M1980_F24_F12',
        'Dist_KAMA'
    ]
    
    # --- Hybrid Trend-Residual Model ---
    train_mask = (df.index <= '2026-06-18') & df['NASDAQ_Close'].notna() & df[features].notna().all(axis=1)
    
    X_train = df.loc[train_mask, features]
    y_train = df.loc[train_mask, 'NASDAQ_Close']
    
    print(f"Training NASDAQ Hybrid Model on {len(X_train)} historical weeks...")
    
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
    df['Rolling_Vol_20'] = df['NASDAQ_Close'].pct_change().rolling(window=20).std()
    
    df['Meta_Target'] = triple_barrier_meta_labeling(
        df, 
        price_col='NASDAQ_Close', 
        side_col='Primary_Side',
        t_horizon=12, 
        pt_mult=2.0, 
        sl_mult=2.0
    )
    
    df[features] = df[features].ffill().fillna(0)
    
    train_mask_meta = df['Meta_Target'].notna()
    X_train_meta = df.loc[train_mask_meta, features]
    y_train_meta = df.loc[train_mask_meta, 'Meta_Target']
    
    print(f"Training NASDAQ Meta Model on {len(X_train_meta)} weeks...")
    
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
    
    # Filter target forecasting period (2026-H2 to 2027-05-07)
    future_start = '2026-07-03'
    future_end = '2027-05-07'
    
    forecast_df = df.loc[future_start:future_end, [
        'V16_Predicted_Close', 
        'Primary_Side', 
        'Meta_Probability', 
        'Final_Signal',
        'NASDAQ_M1980_F12',
        'NASDAQ_M1980_F24'
    ]]
    
    out_csv = os.path.join(base_dir, 'scratch', 'nasdaq_gpu_forecast.csv')
    forecast_df.to_csv(out_csv)
    print(f"Saved NASDAQ GPU forecast to {out_csv}")
    
    # --- Compare with SP500 GPU Forecast ---
    sp500_path = os.path.join(base_dir, 'scratch', 'future_forecast_comparison.csv')
    if os.path.exists(sp500_path):
        df_sp500 = pd.read_csv(sp500_path, index_col='Date', parse_dates=True)
        common_dates = forecast_df.index.intersection(df_sp500.index)
        
        ndq_sub = forecast_df.loc[common_dates]
        spx_sub = df_sp500.loc[common_dates]
        
        # Calculate similarity between SP500 GPU and NASDAQ GPU
        corr_pred = ndq_sub['V16_Predicted_Close'].corr(spx_sub['GPU_Pred_Close'])
        corr_prob = ndq_sub['Meta_Probability'].corr(spx_sub['GPU_Meta_Prob'])
        side_align = (ndq_sub['Primary_Side'] == spx_sub['GPU_Primary_Side']).sum() / len(common_dates) * 100
        sig_align = (ndq_sub['Final_Signal'] == spx_sub['GPU_Final_Signal']).sum() / len(common_dates) * 100
        
        print("\n==================================================")
        print("   SIMILARITY BETWEEN NASDAQ GPU & SP500 GPU FORECASTS")
        print("==================================================")
        print(f"Predicted Close Price Correlation: {corr_pred:.4f}")
        print(f"Meta Probability Correlation: {corr_prob:.4f}")
        print(f"Directional Alignment (Primary_Side): {side_align:.2f}%")
        print(f"Final Trading Signal Alignment (Final_Signal): {sig_align:.2f}%")
        
        # Print comparative table
        print("\nNASDAQ GPU vs S&P 500 GPU (2026-H2 to 2027-H1):")
        comp_display = pd.DataFrame({
            'NASDAQ_Pred_Close': ndq_sub['V16_Predicted_Close'],
            'SP500_Pred_Close': spx_sub['GPU_Pred_Close'],
            'NASDAQ_Side': ndq_sub['Primary_Side'],
            'SP500_Side': spx_sub['GPU_Primary_Side'],
            'NASDAQ_Meta_Prob': ndq_sub['Meta_Probability'],
            'SP500_Meta_Prob': spx_sub['GPU_Meta_Prob'],
            'NASDAQ_Final_Signal': ndq_sub['Final_Signal'],
            'SP500_Final_Signal': spx_sub['GPU_Final_Signal']
        }, index=common_dates)
        print(comp_display.to_string())
    else:
        print("\n[WARNING] S&P500 forecast comparison file not found for comparison.")
        print(forecast_df.to_string())

if __name__ == '__main__':
    main()
