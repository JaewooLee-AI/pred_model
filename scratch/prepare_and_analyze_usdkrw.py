import os
import pandas as pd
import numpy as np

def prepare_data():
    csv_path = "/Users/jwlee/project/pred_model/data/rebuilt/USDKRW.csv"
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        return False
        
    df = pd.read_csv(csv_path)
    print(f"Original USDKRW columns: {df.columns.tolist()}")
    
    # 1. Fill Close missing values using backfill first (since 1995 is missing), then ffill
    df['USDKRW_Close'] = df['USDKRW_Close'].bfill().ffill()
    
    # 2. Keep only Date, F12, F24, Close columns
    keep_cols = [
        'Date',
        'USDKRW_M1980_F12', 'USDKRW_M1980_F24',
        'USDKRW_M2000_F12', 'USDKRW_M2000_F24',
        'USDKRW_Close'
    ]
    
    # Check if all exist
    missing = [c for c in keep_cols if c not in df.columns]
    if missing:
        print(f"Error: Missing required columns: {missing}")
        return False
        
    df_cleaned = df[keep_cols].copy()
    print(f"Cleaned USDKRW columns: {df_cleaned.columns.tolist()}")
    print(f"Close missing count: {df_cleaned['USDKRW_Close'].isna().sum()}")
    
    # Save back to CSV
    df_cleaned.to_csv(csv_path, index=False)
    print(f"Saved cleaned USDKRW.csv back to {csv_path}")
    return True

def write_train_consensus():
    code = """import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import matplotlib.pyplot as plt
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
    
    df = pd.read_csv(rebuilt_path, index_col='Date', parse_dates=True).sort_index()
    
    # 1. Backcasting missing M2000 features
    print("Checking missing M2000 features for backcasting...")
    m2000_cols = ['USDKRW_M2000_F12', 'USDKRW_M2000_F24']
    m1980_cols = ['USDKRW_M1980_F12', 'USDKRW_M1980_F24']
    
    for target in m2000_cols:
        missing_mask = df[target].isna() & df[m1980_cols].notna().all(axis=1) & df['USDKRW_Close'].notna()
        train_mask = df[target].notna() & df[m1980_cols].notna().all(axis=1) & df['USDKRW_Close'].notna()
        if missing_mask.sum() > 0:
            print(f"Backcasting USDKRW {target} ({missing_mask.sum()} missing rows)...")
            X_train = df.loc[train_mask, m1980_cols + ['USDKRW_Close']]
            y_train = df.loc[train_mask, target]
            X_missing = df.loc[missing_mask, m1980_cols + ['USDKRW_Close']]
            
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            model.fit(X_train, y_train)
            df.loc[missing_mask, target] = np.clip(model.predict(X_missing), 0, 100)
            
    print("M2000 backcasting complete.")
    
    # 2. Consensus Feature Engineering
    df['KAMA_10'] = compute_kama(df['USDKRW_Close'], n=10)
    df['Dist_KAMA'] = (df['USDKRW_Close'] / df['KAMA_10']) - 1
    df['Time_Index'] = np.arange(len(df))
    
    df['Consensus_F12'] = (df['USDKRW_M1980_F12'] + df['USDKRW_M2000_F12']) / 2.0
    df['Consensus_F24'] = (df['USDKRW_M1980_F24'] + df['USDKRW_M2000_F24']) / 2.0
    df['Spread_Consensus_24_12'] = df['Consensus_F24'] - df['Consensus_F12']
    df['Velocity_Consensus_F12'] = df['Consensus_F12'] - df['Consensus_F12'].shift(4)
    df['Velocity_Consensus_F24'] = df['Consensus_F24'] - df['Consensus_F24'].shift(4)
    df['Bull_Agreement_F12'] = np.minimum(df['USDKRW_M1980_F12'], df['USDKRW_M2000_F12'])
    
    features_consensus = [
        'Time_Index',
        'Consensus_F12', 'Consensus_F24',
        'Spread_Consensus_24_12',
        'Velocity_Consensus_F12', 'Velocity_Consensus_F24',
        'Bull_Agreement_F12',
        'Dist_KAMA'
    ]
    
    # 3. Train Primary Model
    train_mask = (df.index <= '2026-06-21') & df['USDKRW_Close'].notna() & df[features_consensus].notna().all(axis=1)
    X_train = df.loc[train_mask, features_consensus]
    y_train = df.loc[train_mask, 'USDKRW_Close']
    
    print(f"Training primary model on {len(X_train)} historical weeks...")
    base_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    base_model.fit(X_train, y_train)
    base_pred_train = base_model.predict(X_train)
    
    residuals = y_train - base_pred_train
    xgb_reg = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1)
    xgb_reg.fit(X_train, residuals)
    
    # Predict for all
    X_all_filled = df[features_consensus].ffill().fillna(0)
    df['Predicted_Close'] = base_model.predict(X_all_filled) + xgb_reg.predict(X_all_filled)
    df['Primary_Side'] = np.where(df['Predicted_Close'].diff() > 0, 1, -1)
    
    # 4. Meta-Labeling Classifier
    df['Rolling_Vol_20'] = df['USDKRW_Close'].pct_change().rolling(window=20).std()
    df['Meta_Target'] = triple_barrier_meta_labeling(
        df, 
        price_col='USDKRW_Close', 
        side_col='Primary_Side',
        t_horizon=12, 
        pt_mult=2.0, 
        sl_mult=2.0
    )
    
    train_mask_meta = df['Meta_Target'].notna()
    X_train_meta = df.loc[train_mask_meta, features_consensus]
    y_train_meta = df.loc[train_mask_meta, 'Meta_Target']
    
    print(f"Training meta-labeling model on {len(X_train_meta)} success labels...")
    meta_model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, n_jobs=-1, eval_metric='logloss')
    meta_model.fit(X_train_meta, y_train_meta)
    df['Meta_Probability'] = meta_model.predict_proba(X_all_filled)[:, 1]
    
    # Optimize threshold for F1-score
    best_threshold = 0.5
    best_f1 = -1
    y_true_train = y_train_meta.values.astype(int)
    probs_train = df.loc[train_mask_meta, 'Meta_Probability'].values
    
    for t in np.arange(0.40, 0.91, 0.01):
        y_pred_temp = (probs_train >= t).astype(int)
        score = f1_score(y_true_train, y_pred_temp, pos_label=1, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = t
            
    df['Final_Signal'] = np.where(df['Meta_Probability'] >= best_threshold, df['Primary_Side'], 0)
    
    # Save final CSV
    outputs_dir = os.path.join(base_dir, 'pipeline', 'usdkrw', 'outputs')
    os.makedirs(outputs_dir, exist_ok=True)
    consensus_csv_path = os.path.join(outputs_dir, 'usdkrw_consensus_final.csv')
    df.to_csv(consensus_csv_path)
    print(f"Saved consensus final data to {consensus_csv_path}")
    
    # Calculate performance metrics
    y_pred_final = (probs_train >= best_threshold).astype(int)
    hist_acc = accuracy_score(y_true_train, y_pred_final)
    hist_prec = precision_score(y_true_train, y_pred_final, pos_label=1, zero_division=0)
    hist_rec = recall_score(y_true_train, y_pred_final, pos_label=1, zero_division=0)
    
    print("==================================================")
    print("      USDKRW 합의 지표 모델 과거 역사적 성과 검증 결과")
    print("==================================================")
    print(f"역사적 평가 기간: {df.loc[train_mask_meta].index.min().strftime('%Y-%m-%d')} ~ {df.loc[train_mask_meta].index.max().strftime('%Y-%m-%d')} ({len(y_true_train)}주)")
    print(f"성공(TP hit) 수: {sum(y_true_train == 1)} | 실패(SL/Time hit) 수: {sum(y_true_train == 0)}")
    print("--------------------------------------------------")
    print(f"인샘플 모델 정확도 (Accuracy): {hist_acc*100:.2f}%")
    print(f"인샘플 모델 정밀도 (Precision - Win Rate): {hist_prec*100:.2f}%")
    print(f"인샘플 모델 재현율 (Recall): {hist_rec*100:.2f}%")
    print(f"★ 인샘플 성공 클래스 F1-Score: {best_f1*100:.2f}% (Threshold: {best_threshold:.2f})")
    print("==================================================")
    
    # Generate Shaded Regions Chart
    df_plot = df[df.index >= '2023-01-01'].copy()
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 11), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    
    valid_close = df_plot['USDKRW_Close']
    ax1.plot(df_plot.index, valid_close, label='True USDKRW Close', color='#ffffff', linewidth=2.5)
    ax1.plot(df_plot.index, df_plot['Predicted_Close'], label='Consensus Prediction', color='#17becf', linestyle='--', linewidth=1.8)
    
    long_mask = df_plot['Final_Signal'] == 1
    short_mask = df_plot['Final_Signal'] == -1
    
    ax1.fill_between(df_plot.index, valid_close.min()*0.95, valid_close.max()*1.05, where=long_mask, color='#2ecc71', alpha=0.15, label='Bullish Signal (Long)')
    ax1.fill_between(df_plot.index, valid_close.min()*0.95, valid_close.max()*1.05, where=short_mask, color='#e74c3c', alpha=0.15, label='Bearish Signal (Short)')
    
    future_start_date = df[df['USDKRW_Close'].notna()].index.max()
    ax1.axvline(future_start_date, color='#ff7f0e', linestyle=':', label=f'Forecast Start ({future_start_date.strftime("%Y-%m-%d")})', alpha=0.9, linewidth=2)
    
    ax1.set_title('USDKRW Consensus Model Shaded Regions (Red/Green)', fontsize=15, fontweight='bold', pad=15)
    ax1.set_ylabel('Exchange Rate (USDKRW)', fontsize=12)
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(True, color='#444444', linestyle=':', alpha=0.5)
    
    ax2.plot(df_plot.index, df_plot['Meta_Probability'] * 100, label='Meta Probability (%)', color='#ff7f0e', linewidth=1.5)
    ax2.axhline(best_threshold * 100, color='#e74c3c', linestyle='--', alpha=0.8, label=f'Threshold ({best_threshold*100:.0f}%)')
    
    ax2.fill_between(df_plot.index, 0, 100, where=long_mask, color='#2ecc71', alpha=0.15)
    ax2.fill_between(df_plot.index, 0, 100, where=short_mask, color='#e74c3c', alpha=0.15)
    
    ax2.axvline(future_start_date, color='#ff7f0e', linestyle=':', alpha=0.9, linewidth=2)
    ax2.set_ylabel('Confidence Probability (%)', fontsize=12)
    ax2.set_xlabel('Date', fontsize=12)
    ax2.set_ylim(0, 100)
    ax2.legend(loc='lower left', fontsize=10)
    ax2.grid(True, color='#444444', linestyle=':', alpha=0.5)
    
    plt.tight_layout()
    chart_path = os.path.join(outputs_dir, 'usdkrw_consensus_shaded_regions.png')
    plt.savefig(chart_path, dpi=300)
    print(f"\nSaved visualization to {chart_path}")
    
    # Copy to artifact folder
    artifact_dir = '/Users/jwlee/.gemini/antigravity/brain/10287b85-9d07-429d-a7c6-92ea1f805776'
    os.makedirs(artifact_dir, exist_ok=True)
    os.system(f'cp {chart_path} {os.path.join(artifact_dir, "usdkrw_consensus_shaded_regions.png")}')
    print(f"Copied visualization to artifact directory.")

if __name__ == '__main__':
    main()
"""
    train_path = "/Users/jwlee/project/pred_model/pipeline/usdkrw/train_usdkrw_consensus.py"
    with open(train_path, 'w', encoding='utf-8') as f:
        f.write(code)
    print(f"Written consensus training script to {train_path}")

if __name__ == "__main__":
    if prepare_data():
        write_train_consensus()
