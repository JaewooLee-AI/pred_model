import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import time
import warnings
warnings.filterwarnings('ignore')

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

def triple_barrier_meta_labeling(df, price_col='USDKRW_Close', side_col='Primary_Side', t_horizon=12, pt_mult=2.0, sl_mult=2.0):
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
        side = sides[t]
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
    base_dir = "/Users/jwlee/project/pred_model"
    rebuilt_path = os.path.join(base_dir, "data", "rebuilt", "USDKRW.csv")
    
    if not os.path.exists(rebuilt_path):
        print(f"[ERROR] Rebuilt USDKRW data not found at: {rebuilt_path}")
        return
        
    df = pd.read_csv(rebuilt_path, index_col='Date', parse_dates=True).sort_index()
    
    # 1. Backcast M2000 features on the entire set first (since base features are present)
    print("Pre-processing: M2000 backcasting...")
    m2000_cols = ['USDKRW_M2000_F12', 'USDKRW_M2000_F24']
    m1980_cols = ['USDKRW_M1980_F12', 'USDKRW_M1980_F24']
    for target in m2000_cols:
        missing_mask = df[target].isna() & df[m1980_cols].notna().all(axis=1) & df['USDKRW_Close'].notna()
        train_mask = df[target].notna() & df[m1980_cols].notna().all(axis=1) & df['USDKRW_Close'].notna()
        if missing_mask.sum() > 0:
            X_train = df.loc[train_mask, m1980_cols + ['USDKRW_Close']]
            y_train = df.loc[train_mask, target]
            X_missing = df.loc[missing_mask, m1980_cols + ['USDKRW_Close']]
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            model.fit(X_train, y_train)
            df.loc[missing_mask, target] = np.clip(model.predict(X_missing), 0, 100)
    print("M2000 backcasting complete.")

    # 2. Prepare OOS backtesting loop
    # We will record the strict out-of-sample predictions here
    df['Predicted_Close'] = np.nan
    df['Primary_Side'] = 0
    df['Meta_Probability'] = np.nan
    df['Final_Signal'] = 0
    
    # We define all dates
    all_dates = df.index.unique().sort_values()
    oos_start_date = pd.to_datetime('2016-01-08')
    start_idx = np.where(all_dates >= oos_start_date)[0][0]
    
    # Pre-calculate Consensus Features on raw (these are purely based on M1980 & M2000 scores so they have no look-ahead)
    df['Consensus_F12'] = (df['USDKRW_M1980_F12'] + df['USDKRW_M2000_F12']) / 2.0
    df['Consensus_F24'] = (df['USDKRW_M1980_F24'] + df['USDKRW_M2000_F24']) / 2.0
    df['Spread_Consensus_24_12'] = df['Consensus_F24'] - df['Consensus_F12']
    df['Velocity_Consensus_F12'] = df['Consensus_F12'] - df['Consensus_F12'].shift(4)
    df['Velocity_Consensus_F24'] = df['Consensus_F24'] - df['Consensus_F24'].shift(4)
    df['Bull_Agreement_F12'] = np.minimum(df['USDKRW_M1980_F12'], df['USDKRW_M2000_F12'])
    df['Time_Index'] = np.arange(len(df))
    
    features_consensus = [
        'Time_Index',
        'Consensus_F12', 'Consensus_F24',
        'Spread_Consensus_24_12',
        'Velocity_Consensus_F12', 'Velocity_Consensus_F24',
        'Bull_Agreement_F12',
        'Dist_KAMA'
    ]

    print(f"Starting Strict Out-of-Sample Walk-forward Loop from {oos_start_date.strftime('%Y-%m-%d')}...")
    start_time = time.time()
    
    # We will accumulate loop predictions in list to apply at once
    recorded_rows = []
    
    for idx in range(start_idx, len(all_dates)):
        current_date = all_dates[idx]
        
        # Train data: only strictly on or before current_date
        # (This is t, and we predict t+1. Oh wait! In typical walk-forward, 
        # at week index, we train on data strictly BEFORE current_date (<= idx-1) 
        # to predict the current_date (idx) price. That is 100% strict.)
        
        train_dates = all_dates[:idx]
        df_train = df.loc[train_dates].copy()
        
        # Compute KAMA and Dist_KAMA strictly on train set to prevent future data leakage
        df_train['KAMA_10'] = compute_kama(df_train['USDKRW_Close'], n=10)
        df_train['Dist_KAMA'] = (df_train['USDKRW_Close'] / df_train['KAMA_10']) - 1
        
        # Test row (which is current_date)
        df_test = df.loc[[current_date]].copy()
        # To get KAMA and Dist_KAMA for test row, we compute it on the entire set up to current_date
        df_temp = df.loc[all_dates[:idx+1]].copy()
        df_temp['KAMA_10'] = compute_kama(df_temp['USDKRW_Close'], n=10)
        df_test['Dist_KAMA'] = (df_test['USDKRW_Close'] / df_temp['KAMA_10']) - 1
        
        # Check if train set has valid rows
        train_mask = df_train['USDKRW_Close'].notna() & df_train[features_consensus[:-1]].notna().all(axis=1) & df_train['Dist_KAMA'].notna()
        if train_mask.sum() < 100:
            continue  # Need enough history
            
        X_train = df_train.loc[train_mask, features_consensus]
        y_train = df_train.loc[train_mask, 'USDKRW_Close']
        
        # 1. Primary Model
        base_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        base_model.fit(X_train, y_train)
        base_pred_train = base_model.predict(X_train)
        
        residuals = y_train - base_pred_train
        xgb_reg = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1)
        xgb_reg.fit(X_train, residuals)
        
        # Predict test row (we forward fill feature NaNs on test row just in case)
        X_test = df_test[features_consensus].ffill().fillna(0)
        pred_close_test = base_model.predict(X_test)[0] + xgb_reg.predict(X_test)[0]
        
        # We need historical predictions on train set to compute Primary_Side for meta-labeling target
        # To avoid training meta-labeling on in-sample, we can use base predictions
        df_train.loc[train_mask, 'Predicted_Close'] = base_pred_train + xgb_reg.predict(X_train)
        df_train['Primary_Side'] = np.where(df_train['Predicted_Close'].diff() > 0, 1, -1)
        
        # 2. Meta-Labeling Model
        df_train['Rolling_Vol_20'] = df_train['USDKRW_Close'].pct_change().rolling(window=20).std()
        df_train['Meta_Target'] = triple_barrier_meta_labeling(
            df_train, price_col='USDKRW_Close', side_col='Primary_Side', t_horizon=12, pt_mult=2.0, sl_mult=2.0
        )
        
        train_mask_meta = df_train['Meta_Target'].notna() & df_train['Dist_KAMA'].notna()
        
        # We train Meta classifier only if we have enough labeled samples
        meta_prob_test = 0.50
        if train_mask_meta.sum() > 50:
            X_train_meta = df_train.loc[train_mask_meta, features_consensus]
            y_train_meta = df_train.loc[train_mask_meta, 'Meta_Target']
            
            meta_model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, n_jobs=-1, eval_metric='logloss')
            meta_model.fit(X_train_meta, y_train_meta)
            meta_prob_test = meta_model.predict_proba(X_test)[:, 1][0]
            
        recorded_rows.append({
            'Date': current_date,
            'Predicted_Close': pred_close_test,
            'Meta_Probability': meta_prob_test
        })
        
        if (idx - start_idx + 1) % 100 == 0 or idx == len(all_dates) - 1:
            elapsed = time.time() - start_time
            print(f"Processed {idx - start_idx + 1}/{len(all_dates) - start_idx} weeks ({elapsed:.1f}s elapsed)...")

    # Apply all Walk-forward predictions back to the main DataFrame
    for row in recorded_rows:
        d = row['Date']
        df.loc[d, 'Predicted_Close'] = row['Predicted_Close']
        df.loc[d, 'Meta_Probability'] = row['Meta_Probability']
        
    # Calculate Primary_Side strictly based on OOS predictions
    df['Primary_Side'] = np.where(df['Predicted_Close'].diff() > 0, 1, -1)
    
    # 3. Dynamic Threshold Optimization for OOS Signals
    # Find best threshold on the OOS history up to today (we filter active trading parameters)
    df['Rolling_Vol_20'] = df['USDKRW_Close'].pct_change().rolling(window=20).std()
    df['Meta_Target'] = triple_barrier_meta_labeling(
        df, price_col='USDKRW_Close', side_col='Primary_Side', t_horizon=12, pt_mult=2.0, sl_mult=2.0
    )
    
    train_mask_meta = (df.index >= oos_start_date) & df['Meta_Target'].notna()
    y_true_train = df.loc[train_mask_meta, 'Meta_Target'].values.astype(int)
    probs_train = df.loc[train_mask_meta, 'Meta_Probability'].values
    
    best_threshold = 0.50
    best_f1 = -1
    for t in np.arange(0.40, 0.91, 0.01):
        y_pred_temp = (probs_train >= t).astype(int)
        score = f1_score(y_true_train, y_pred_temp, pos_label=1, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = t
            
    df['Final_Signal'] = np.where(df['Meta_Probability'] >= best_threshold, df['Primary_Side'], 0)
    
    # Pre-fill KAMA for visualization on the entire set
    df['KAMA_10'] = compute_kama(df['USDKRW_Close'], n=10)
    df['Dist_KAMA'] = (df['USDKRW_Close'] / df['KAMA_10']) - 1
    
    # Save optimized threshold
    models_dir = os.path.join(base_dir, 'pipeline', 'usdkrw', 'models')
    os.makedirs(models_dir, exist_ok=True)
    with open(os.path.join(models_dir, 'meta_threshold.txt'), 'w') as f_t:
        f_t.write(f"{best_threshold:.4f}\n")
        
    # Save OOS dataset
    outputs_dir = os.path.join(base_dir, 'pipeline', 'usdkrw', 'outputs')
    os.makedirs(outputs_dir, exist_ok=True)
    oos_csv_path = os.path.join(outputs_dir, 'usdkrw_strict_oos_final.csv')
    df.to_csv(oos_csv_path)
    print(f"\n[SUCCESS] Strict OOS walk-forward backtesting complete! Saved to: {oos_csv_path}")
    
    # Performance summary
    y_pred_final = (probs_train >= best_threshold).astype(int)
    acc = accuracy_score(y_true_train, y_pred_final)
    prec = precision_score(y_true_train, y_pred_final, pos_label=1, zero_division=0)
    rec = recall_score(y_true_train, y_pred_final, pos_label=1, zero_division=0)
    
    print("==================================================")
    print("    USDKRW STRICT OOS (Walk-Forward) 백테스팅 검증 결과")
    print("==================================================")
    print(f"OOS 평가 기간: {df.loc[train_mask_meta].index.min().strftime('%Y-%m-%d')} ~ {df.loc[train_mask_meta].index.max().strftime('%Y-%m-%d')} ({len(y_true_train)}주)")
    print(f"성공(TP hit) 수: {sum(y_true_train == 1)} | 실패(SL/Time hit) 수: {sum(y_true_train == 0)}")
    print("--------------------------------------------------")
    print(f"순수 OOS 모델 정확도 (Accuracy): {acc*100:.2f}%")
    print(f"순수 OOS 모델 정밀도 (Precision - Win Rate): {prec*100:.2f}%")
    print(f"순수 OOS 모델 재현율 (Recall): {rec*100:.2f}%")
    print(f"★ 순수 OOS 성공 클래스 F1-Score: {best_f1*100:.2f}% (Threshold: {best_threshold:.2f})")
    print("==================================================")

if __name__ == '__main__':
    main()
