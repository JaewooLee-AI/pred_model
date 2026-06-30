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

# 3. Model Pipeline Function
def run_pipeline(df, features, name):
    print(f"\nRunning forecasting pipeline for {name}...")
    
    # --- Hybrid Trend-Residual Model ---
    # Separate historical data (training) and future data
    # Last date with actual close price is 2026-06-18
    train_mask = (df.index <= '2026-06-18') & df['SP500_Close'].notna() & df[features].notna().all(axis=1)
    
    X_train = df.loc[train_mask, features]
    y_train = df.loc[train_mask, 'SP500_Close']
    
    X_all = df[features]
    
    # 1. Base Trend Model (Ridge)
    base_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    base_model.fit(X_train, y_train)
    base_pred_train = base_model.predict(X_train)
    
    # 2. Residuals
    residuals = y_train - base_pred_train
    
    # 3. Non-linear Residual Model (XGBoost)
    xgb_model = xgb.XGBRegressor(
        n_estimators=100, 
        max_depth=4, 
        learning_rate=0.05, 
        random_state=42,
        n_jobs=-1
    )
    xgb_model.fit(X_train, residuals)
    
    # 4. Final Prediction on All Data (Historical + Future)
    X_all_filled = X_all.ffill().fillna(0)
    base_pred_all = base_model.predict(X_all_filled)
    residual_pred_all = xgb_model.predict(X_all_filled)
    final_pred_all = base_pred_all + residual_pred_all
    
    df['V16_Predicted_Close'] = final_pred_all
    df['Primary_Side'] = np.where(df['V16_Predicted_Close'].diff() > 0, 1, -1)
    
    # --- Meta Labeling Classifier ---
    df['Rolling_Vol_20'] = df['SP500_Close'].pct_change().rolling(window=20).std()
    
    df['Meta_Target'] = triple_barrier_meta_labeling(
        df, 
        price_col='SP500_Close', 
        side_col='Primary_Side',
        t_horizon=12, 
        pt_mult=2.0, 
        sl_mult=2.0
    )
    
    meta_features = features
    
    df[meta_features] = df[meta_features].ffill().fillna(0)
    
    train_mask_meta = df['Meta_Target'].notna()
    X_train_meta = df.loc[train_mask_meta, meta_features]
    y_train_meta = df.loc[train_mask_meta, 'Meta_Target']
    
    meta_model = xgb.XGBClassifier(
        n_estimators=100, 
        max_depth=3, 
        learning_rate=0.05, 
        random_state=42,
        n_jobs=-1,
        eval_metric='logloss'
    )
    meta_model.fit(X_train_meta, y_train_meta)
    
    X_all_filled_meta = df[meta_features]
    prob_success = meta_model.predict_proba(X_all_filled_meta)[:, 1]
    df['Meta_Probability'] = prob_success
    
    # Optimize Threshold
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
            
    print(f"[{name}] Optimized Meta Threshold: {best_threshold:.2f} (In-Sample F1: {best_f1*100:.2f}%)")
    
    df['Final_Signal'] = np.where(df['Meta_Probability'] >= best_threshold, df['Primary_Side'], 0)
    
    return df

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    cpu_path = os.path.join(base_dir, 'data', 'rebuilt', 'SP500.csv')
    gpu_path = os.path.join(base_dir, 'data', 'rebuilt', 'SP500_M1980.csv')
    
    df_cpu = pd.read_csv(cpu_path, index_col='Date', parse_dates=True).sort_index()
    df_gpu = pd.read_csv(gpu_path, index_col='Date', parse_dates=True).sort_index()
    
    # Use CPU close prices as ground truth, clear dates after 2026-06-18 to represent future
    close_prices = df_cpu['SP500_Close'].copy()
    close_prices.loc[close_prices.index > '2026-06-18'] = np.nan
    
    df_cpu['SP500_Close'] = close_prices
    df_gpu['SP500_Close'] = close_prices
    
    # Compute KAMA and Dist_KAMA
    df_cpu['KAMA_10'] = compute_kama(df_cpu['SP500_Close'], n=10)
    df_gpu['KAMA_10'] = compute_kama(df_gpu['SP500_Close'], n=10)
    
    df_cpu['Dist_KAMA'] = (df_cpu['SP500_Close'] / df_cpu['KAMA_10']) - 1
    df_gpu['Dist_KAMA'] = (df_gpu['SP500_Close'] / df_gpu['KAMA_10']) - 1
    
    # Compute spreads
    df_cpu['Spread_M1980_F24_F12'] = df_cpu['SP500_M1980_F24'] - df_cpu['SP500_M1980_F12']
    df_gpu['Spread_M1980_F24_F12'] = df_gpu['SP500_M1980_F24'] - df_gpu['SP500_M1980_F12']
    
    # Compute Time_Index
    df_cpu['Time_Index'] = np.arange(len(df_cpu))
    df_gpu['Time_Index'] = np.arange(len(df_gpu))
    
    features = [
        'Time_Index',
        'SP500_M1980_F12', 'SP500_M1980_F24',
        'Spread_M1980_F24_F12',
        'Dist_KAMA'
    ]
    
    # Run pipelines
    df_cpu = run_pipeline(df_cpu, features, "CPU Model")
    df_gpu = run_pipeline(df_gpu, features, "GPU Model")
    
    # Identify overlapping future period
    future_start = '2026-07-03'
    future_end = '2027-05-07' # Max date in GPU file
    
    sub_cpu = df_cpu.loc[future_start:future_end]
    sub_gpu = df_gpu.loc[future_start:future_end]
    
    # Common index
    common_idx = sub_cpu.index.intersection(sub_gpu.index)
    sub_cpu = sub_cpu.loc[common_idx]
    sub_gpu = sub_gpu.loc[common_idx]
    
    print("\n==================================================")
    print(f"   FORECAST COMPARISON FOR {future_start} TO {future_end}")
    print("==================================================")
    
    pred_cpu = sub_cpu['V16_Predicted_Close']
    pred_gpu = sub_gpu['V16_Predicted_Close']
    
    mae = (pred_cpu - pred_gpu).abs().mean()
    rmse = np.sqrt(((pred_cpu - pred_gpu) ** 2).mean())
    corr_pred = pred_cpu.corr(pred_gpu)
    
    prob_cpu = sub_cpu['Meta_Probability']
    prob_gpu = sub_gpu['Meta_Probability']
    corr_prob = prob_cpu.corr(prob_gpu)
    
    side_cpu = sub_cpu['Primary_Side']
    side_gpu = sub_gpu['Primary_Side']
    side_alignment = (side_cpu == side_gpu).sum() / len(common_idx) * 100
    
    sig_cpu = sub_cpu['Final_Signal']
    sig_gpu = sub_gpu['Final_Signal']
    sig_alignment = (sig_cpu == sig_gpu).sum() / len(common_idx) * 100
    
    print(f"Predicted Close Price Similarity:")
    print(f"  -> Mean Absolute Error (MAE): {mae:.2f}")
    print(f"  -> Root Mean Squared Error (RMSE): {rmse:.2f}")
    print(f"  -> Pearson Correlation: {corr_pred:.4f}")
    print(f"Meta Probability Similarity:")
    print(f"  -> Pearson Correlation: {corr_prob:.4f}")
    print(f"Directional Alignment Rates:")
    print(f"  -> Primary Direction Alignment (Primary_Side): {side_alignment:.2f}%")
    print(f"  -> Final Trading Signal Alignment (Final_Signal): {sig_alignment:.2f}%")
    
    # Save week-by-week comparison
    comparison_df = pd.DataFrame({
        'CPU_Pred_Close': pred_cpu,
        'GPU_Pred_Close': pred_gpu,
        'Close_Diff': pred_cpu - pred_gpu,
        'CPU_Primary_Side': side_cpu,
        'GPU_Primary_Side': side_gpu,
        'CPU_Meta_Prob': prob_cpu,
        'GPU_Meta_Prob': prob_gpu,
        'CPU_Final_Signal': sig_cpu,
        'GPU_Final_Signal': sig_gpu
    }, index=common_idx)
    
    out_csv = os.path.join(base_dir, 'scratch', 'future_forecast_comparison.csv')
    comparison_df.to_csv(out_csv)
    print(f"\nSaved detailed comparison to {out_csv}")
    
    # Display the comparison table
    print("\nDetailed Week-by-Week Forecasts (2026-H2 to 2027-H1):")
    pd.set_option('display.max_rows', 100)
    print(comparison_df.to_string())

if __name__ == '__main__':
    main()
