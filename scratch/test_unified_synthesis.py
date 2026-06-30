import os
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import xgboost as xgb
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings('ignore')

# Align to Friday
def align_to_friday(date_series):
    diff = date_series.dt.weekday - 4
    diff = np.where(diff > 3, diff - 7, diff)
    diff = np.where(diff < -3, diff + 7, diff)
    return date_series - pd.to_timedelta(diff, unit='D')

# KAMA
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

# Backcast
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

# Triple Barrier
def triple_barrier_meta_labeling(df, price_col, side_col, vol_col, t_horizon=12, pt_mult=2.0, sl_mult=2.0):
    prices = df[price_col].values
    sides = df[side_col].values
    volatility = df[vol_col].values
    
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
    print("--- SIMULATING SYNTHESIS & CROSS-ASSET FEEDBACK MODEL ---")
    
    # 1. Load baseline SP500 features and add External_PRED
    sp500_df = pd.read_csv('SP500/V16_Strict_OOS/outputs/sp500_v16_backcasted.csv', index_col='Date', parse_dates=True)
    
    pred_df = pd.read_csv('SP500/SP500_PRED.csv')
    pred_df['Date'] = pd.to_datetime(pred_df['Date'].astype(str).str.replace('.', '-'))
    pred_df = pred_df.rename(columns={'Close': 'External_PRED'})
    pred_df['Date'] = align_to_friday(pred_df['Date'])
    pred_df = pred_df.groupby('Date')['External_PRED'].mean().reset_index()
    pred_df = pred_df.set_index('Date')
    
    sp500_df = sp500_df.join(pred_df, how='left')
    sp500_df['External_PRED'] = backcast_feature(sp500_df, 'External_PRED', ['SP500_Close'])
    sp500_df['PRED_Slope'] = sp500_df['External_PRED'].diff(4)
    sp500_df['PRED_Accel'] = sp500_df['PRED_Slope'].diff(4)
    
    sp500_df['KAMA_10'] = compute_kama(sp500_df['SP500_Close'], n=10)
    sp500_df['Spread_M1980_F24_F12'] = sp500_df['SP500_M1980_F24'] - sp500_df['SP500_M1980_F12']
    sp500_df['Spread_M2000_F24_F12'] = sp500_df['SP500_M2000_F24'] - sp500_df['SP500_M2000_F12']
    sp500_df['Spread_Consensus_F12'] = sp500_df['SP500_M2000_F12'] - sp500_df['SP500_M1980_F12']
    sp500_df['Spread_Consensus_F24'] = sp500_df['SP500_M2000_F24'] - sp500_df['SP500_M1980_F24']
    returns = sp500_df['SP500_Close'].pct_change()
    sp500_df['Rolling_Vol_20'] = returns.rolling(window=20).std()
    sp500_df['Dist_KAMA'] = (sp500_df['SP500_Close'] / sp500_df['KAMA_10']) - 1
    sp500_df['Time_Index'] = np.arange(len(sp500_df))
    
    # Train SP500 individual V16 model with PRED features
    sp500_features = [
        'Time_Index',
        'SP500_M1980_F12', 'SP500_M1980_F24',
        'SP500_M2000_F12', 'SP500_M2000_F24',
        'Spread_M1980_F24_F12', 'Spread_M2000_F24_F12',
        'Spread_Consensus_F12', 'Spread_Consensus_F24',
        'Dist_KAMA',
        'External_PRED', 'PRED_Slope', 'PRED_Accel'
    ]
    train_mask = sp500_df['SP500_Close'].notna() & sp500_df[sp500_features].notna().all(axis=1)
    
    X_train = sp500_df.loc[train_mask, sp500_features]
    y_train = sp500_df.loc[train_mask, 'SP500_Close']
    X_all = sp500_df[sp500_features].ffill().fillna(0)
    
    base_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    base_model.fit(X_train, y_train)
    xgb_model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1)
    xgb_model.fit(X_train, y_train - base_model.predict(X_train))
    
    sp500_df['V16_Predicted_Close'] = base_model.predict(X_all) + xgb_model.predict(X_all)
    sp500_df['Primary_Side'] = np.where(sp500_df['V16_Predicted_Close'].diff() > 0, 1, -1)
    sp500_df['Meta_Target'] = triple_barrier_meta_labeling(sp500_df, 'SP500_Close', 'Primary_Side', 'Rolling_Vol_20', 12, 2.0, 2.0)
    
    meta_features = sp500_features
    sp500_df[meta_features] = sp500_df[meta_features].ffill().fillna(0)
    meta_model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, n_jobs=-1)
    meta_model.fit(sp500_df.loc[sp500_df['Meta_Target'].notna(), meta_features], sp500_df.loc[sp500_df['Meta_Target'].notna(), 'Meta_Target'])
    sp500_df['Meta_Probability'] = meta_model.predict_proba(sp500_df[meta_features])[:, 1]
    
    # Save the updated SP500 final dataframe to simulation outputs
    os.makedirs('scratch/sim_outputs', exist_ok=True)
    sp500_df.to_csv('scratch/sim_outputs/sp500_v16_final.csv')
    
    # 2. Simulate Master Sheet Creation
    assets = [
        ('SP500', 'scratch/sim_outputs/sp500_v16_final.csv'),
        ('NASDAQ', 'NASDAQ/V16_Strict_OOS/outputs/nasdaq_v16_final.csv'),
        ('KOSPI', 'KOSPI/V16_Strict_OOS/outputs/kospi_v16_final.csv'),
        ('DX', 'DX/V16_Strict_OOS/outputs/dx_v16_final.csv'),
        ('USDKRW', 'USDKRW/V16_Strict_OOS/outputs/usdkrw_v16_final.csv'),
        ('USDJPY', 'USDJPY/V16_Strict_OOS/outputs/usdjpy_v16_final.csv'),
        ('10YUSB', '10YUSB/V16_Strict_OOS/outputs/10yusb_v16_final.csv'),
        ('GOLD', 'GOLD/V16_Strict_OOS/outputs/gold_v16_final.csv'),
        ('USDEUR', 'USDEUR/V16_Strict_OOS/outputs/usdeur_v16_final.csv'),
        ('WTI', 'WTI/V16_Strict_OOS/outputs/wti_v16_final.csv')
    ]
    
    master_df = None
    for asset, filepath in assets:
        df = pd.read_csv(filepath)
        df['Date'] = pd.to_datetime(df['Date'])
        df['Date'] = align_to_friday(df['Date'])
        df = df.groupby('Date').first().reset_index()
        
        rename_dict = {}
        for col in df.columns:
            if col == 'Date':
                continue
            if not col.upper().startswith(asset.upper() + '_') and not col.upper().startswith('SPREAD_'):
                rename_dict[col] = f"{asset}_{col}"
            elif col.startswith('Spread_'):
                rename_dict[col] = f"{asset}_{col}"
            else:
                rename_dict[col] = col
        df = df.rename(columns=rename_dict)
        
        if master_df is None:
            master_df = df
        else:
            master_df = pd.merge(master_df, df, on='Date', how='outer')
            
    master_df = master_df.sort_values('Date').reset_index(drop=True)
    master_df.to_csv('scratch/sim_outputs/master_macro_sheet.csv', index=False)
    
    # 3. Simulate Unified Cross-Asset Macro Model Training (Sequential Scheme)
    df = pd.read_csv('scratch/sim_outputs/master_macro_sheet.csv', index_col='Date', parse_dates=True)
    
    # 3a. Core Anchors (First stage)
    core_anchors = ['10YUSB', 'DX', 'WTI']
    # 3b. Intermediate Anchor (Second stage)
    sp500_asset = 'SP500'
    # 3c. Dependents (Third stage)
    dependents = ['NASDAQ', 'KOSPI', 'USDKRW', 'USDJPY', 'GOLD', 'USDEUR']
    
    print("\nTraining core anchors...")
    for asset in core_anchors:
        own_features = [
            f'{asset}_Time_Index',
            f'{asset}_M2000_F12', f'{asset}_M2000_F24',
            f'{asset}_Spread_M2000_F24_F12',
            f'{asset}_Dist_KAMA'
        ]
        m1980_f12 = f'{asset}_M1980_F12'
        if m1980_f12 in df.columns:
            own_features.extend([m1980_f12, f'{asset}_M1980_F24', f'{asset}_Spread_M1980_F24_F12', f'{asset}_Spread_Consensus_F12', f'{asset}_Spread_Consensus_F24'])
            
        target_col = f'{asset}_Close'
        train_mask = df[target_col].notna() & df[own_features].notna().all(axis=1)
        
        X_train = df.loc[train_mask, own_features]
        y_train = df.loc[train_mask, target_col]
        
        base_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        base_model.fit(X_train, y_train)
        xgb_model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1)
        xgb_model.fit(X_train, y_train - base_model.predict(X_train))
        
        X_all_filled = df[own_features].ffill().fillna(0)
        df[f'{asset}_Close_pred'] = base_model.predict(X_all_filled) + xgb_model.predict(X_all_filled)
        df[f'{asset}_Primary_Side_pred'] = np.where(df[f'{asset}_Close_pred'].diff() > 0, 1, -1)
        df[f'{asset}_Close_hybrid'] = df[target_col].fillna(df[f'{asset}_Close_pred'])
        df[f'{asset}_KAMA_10_hybrid'] = compute_kama(df[f'{asset}_Close_hybrid'], n=10)
        df[f'{asset}_Dist_KAMA_hybrid'] = (df[f'{asset}_Close_hybrid'] / df[f'{asset}_KAMA_10_hybrid']) - 1

    print("Training intermediate SP500...")
    # SP500 is trained using own features + PRED features + core anchors predictions
    sp500_features = [
        'SP500_Time_Index',
        'SP500_M2000_F12', 'SP500_M2000_F24',
        'SP500_Spread_M2000_F24_F12',
        'SP500_Dist_KAMA',
        'SP500_M1980_F12', 'SP500_M1980_F24',
        'SP500_Spread_M1980_F24_F12',
        'SP500_Spread_Consensus_F12', 'SP500_Spread_Consensus_F24',
        'SP500_External_PRED', 'SP500_PRED_Slope', 'SP500_PRED_Accel'
    ]
    for macro in core_anchors:
        sp500_features.append(f'{macro}_Dist_KAMA_hybrid')
        
    target_col = 'SP500_Close'
    train_mask = df[target_col].notna() & df[sp500_features].notna().all(axis=1)
    
    X_train = df.loc[train_mask, sp500_features]
    y_train = df.loc[train_mask, target_col]
    
    base_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    base_model.fit(X_train, y_train)
    xgb_model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1)
    xgb_model.fit(X_train, y_train - base_model.predict(X_train))
    
    X_all_filled = df[sp500_features].ffill().fillna(0)
    df['SP500_Close_pred'] = base_model.predict(X_all_filled) + xgb_model.predict(X_all_filled)
    df['SP500_Primary_Side_pred'] = np.where(df['SP500_Close_pred'].diff() > 0, 1, -1)
    df['SP500_Close_hybrid'] = df[target_col].fillna(df['SP500_Close_pred'])
    df['SP500_KAMA_10_hybrid'] = compute_kama(df['SP500_Close_hybrid'], n=10)
    df['SP500_Dist_KAMA_hybrid'] = (df['SP500_Close_hybrid'] / df['SP500_KAMA_10_hybrid']) - 1

    print("Training dependents...")
    # Dependents use own features + core anchors predictions + SP500 predictions
    for asset in dependents:
        features = [
            f'{asset}_Time_Index',
            f'{asset}_M2000_F12', f'{asset}_M2000_F24',
            f'{asset}_Spread_M2000_F24_F12',
            f'{asset}_Dist_KAMA'
        ]
        m1980_f12 = f'{asset}_M1980_F12'
        if m1980_f12 in df.columns:
            features.extend([m1980_f12, f'{asset}_M1980_F24', f'{asset}_Spread_M1980_F24_F12', f'{asset}_Spread_Consensus_F12', f'{asset}_Spread_Consensus_F24'])
            
        for macro in core_anchors + [sp500_asset]:
            features.extend([
                f'{macro}_Dist_KAMA_hybrid'
            ])
            
        target_col = f'{asset}_Close'
        train_mask = df[target_col].notna() & df[features].notna().all(axis=1)
        
        X_train = df.loc[train_mask, features]
        y_train = df.loc[train_mask, target_col]
        
        base_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        base_model.fit(X_train, y_train)
        xgb_model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1)
        xgb_model.fit(X_train, y_train - base_model.predict(X_train))
        
        X_all_filled = df[features].ffill().fillna(0)
        df[f'{asset}_Close_pred'] = base_model.predict(X_all_filled) + xgb_model.predict(X_all_filled)
        df[f'{asset}_Primary_Side_pred'] = np.where(df[f'{asset}_Close_pred'].diff() > 0, 1, -1)
        
    # Evaluate unified meta-classifiers
    print("\nEvaluating Unified Meta-Classifiers...")
    results = {}
    all_assets = core_anchors + [sp500_asset] + dependents
    for asset in all_assets:
        df[f'{asset}_Meta_Target'] = triple_barrier_meta_labeling(
            df,
            price_col=f'{asset}_Close',
            side_col=f'{asset}_Primary_Side_pred',
            vol_col=f'{asset}_Rolling_Vol_20',
            t_horizon=12,
            pt_mult=2.0,
            sl_mult=2.0
        )
        
        meta_features = [
            f'{asset}_M2000_F12', f'{asset}_M2000_F24',
            f'{asset}_Spread_M2000_F24_F12',
            f'{asset}_Dist_KAMA'
        ]
        m1980_f12 = f'{asset}_M1980_F12'
        if m1980_f12 in df.columns:
            meta_features.extend([m1980_f12, f'{asset}_M1980_F24', f'{asset}_Spread_M1980_F24_F12', f'{asset}_Spread_Consensus_F12', f'{asset}_Spread_Consensus_F24'])
            
        if asset == 'SP500':
            meta_features.extend(['SP500_External_PRED', 'SP500_PRED_Slope', 'SP500_PRED_Accel'])
            for macro in core_anchors:
                meta_features.append(f'{macro}_Dist_KAMA_hybrid')
            
        if asset in dependents:
            for macro in core_anchors + [sp500_asset]:
                meta_features.extend([
                    f'{macro}_Dist_KAMA_hybrid'
                ])
                
        df[meta_features] = df[meta_features].ffill().fillna(0)
        train_mask = df[f'{asset}_Meta_Target'].notna()
        X_train = df.loc[train_mask, meta_features]
        y_train = df.loc[train_mask, f'{asset}_Meta_Target']
        
        meta_model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, n_jobs=-1)
        meta_model.fit(X_train, y_train)
        
        probs_train = meta_model.predict_proba(X_train)[:, 1]
        
        # Optimize threshold
        best_threshold = 0.5
        best_f1 = -1
        y_true_train = y_train.values
        
        for t in np.arange(0.40, 0.91, 0.01):
            y_pred_temp = (probs_train >= t).astype(int)
            score = f1_score(y_true_train, y_pred_temp, pos_label=1, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_threshold = t
                
        results[asset] = (best_f1 * 100, best_threshold)
        
    print("\n==========================================================")
    print("   Comparison of Unified F1-Scores (Baseline vs New Sim)   ")
    print("==========================================================")
    baseline_f1s = {
        'SP500': 70.70, 'NASDAQ': 71.69, 'KOSPI': 69.85, 'DX': 68.37,
        'USDKRW': 68.93, 'USDJPY': 67.15, '10YUSB': 62.50, 'GOLD': 71.09,
        'USDEUR': 71.78, 'WTI': 66.94
    }
    
    for asset in all_assets:
        base = baseline_f1s[asset]
        new_val, thresh = results[asset]
        diff = new_val - base
        print(f"{asset:8s} | Baseline: {base:.2f}% | New Sim: {new_val:.2f}% | Diff: {diff:+.2f}%p (Thresh: {thresh:.2f})")

if __name__ == '__main__':
    main()
