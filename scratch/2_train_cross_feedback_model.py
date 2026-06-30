import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score
import joblib
import warnings
warnings.filterwarnings('ignore')

# 1. KAMA Calculation Function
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

# 2. Triple Barrier Method for Meta-Labeling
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
        side = sides[t] # 1 or -1
        
        # Define dynamic barriers based on volatility
        upper_barrier = p_t * (1 + vol_t * pt_mult)
        lower_barrier = p_t * (1 - vol_t * sl_mult)
        
        end_idx = min(t + t_horizon, n - 1)
        success = 0 # Default to failure (0)
        
        for i in range(t + 1, end_idx + 1):
            if pd.isna(prices[i]):
                break
                
            p_i = prices[i]
            
            # Hit Upper Barrier
            if p_i >= upper_barrier:
                if side == 1: success = 1 # Long took profit
                else: success = 0 # Short hit stop loss
                break
                
            # Hit Lower Barrier
            elif p_i <= lower_barrier:
                if side == -1: success = 1 # Short took profit
                else: success = 0 # Long hit stop loss
                break
                
        meta_labels[t] = success
        
    return meta_labels

def main():
    base_dir = '/Users/jwlee/project/pred_model'
    df = pd.read_csv(os.path.join(base_dir, 'scratch', 'master_macro_sheet.csv'), index_col='Date', parse_dates=True)
    
    # ------------------ Step 1. Define Core Macro Anchors & Dependent Assets ------------------
    anchors = ['10YUSB', 'DX', 'WTI']
    dependents = ['SP500', 'NASDAQ', 'KOSPI', 'USDKRW', 'USDJPY', 'GOLD', 'USDEUR']
    
    # We will save predicted close prices here
    pred_close_cols = {}
    
    # ------------------ Step 2. Train and Predict Core Macro Anchors ------------------
    print("=== Training Core Macro Anchors (10YUSB, DX, WTI) ===")
    for asset in anchors:
        print(f"Processing Anchor Asset: {asset}...")
        
        # Determine features (with or without M1980)
        own_features = [
            f'{asset}_Time_Index',
            f'{asset}_M2000_F12', f'{asset}_M2000_F24',
            f'{asset}_Spread_M2000_F24_F12',
            f'{asset}_Dist_KAMA'
        ]
        m1980_f12 = f'{asset}_M1980_F12'
        if m1980_f12 in df.columns:
            own_features.extend([m1980_f12, f'{asset}_M1980_F24', f'{asset}_Spread_M1980_F24_F12', f'{asset}_Spread_Consensus_F12', f'{asset}_Spread_Consensus_F24'])
            
        # Select target column
        target_col = f'{asset}_Close'
        
        # Train mask
        train_mask = df[target_col].notna() & df[own_features].notna().all(axis=1)
        X_train = df.loc[train_mask, own_features]
        y_train = df.loc[train_mask, target_col]
        
        # 1. Base Ridge Model
        base_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        base_model.fit(X_train, y_train)
        base_pred_train = base_model.predict(X_train)
        residuals = y_train - base_pred_train
        
        # 2. Residual XGBoost Model
        xgb_model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1)
        xgb_model.fit(X_train, residuals)
        
        # 3. Predict full horizon (including future)
        X_all_filled = df[own_features].ffill().fillna(0)
        base_pred_all = base_model.predict(X_all_filled)
        residual_pred_all = xgb_model.predict(X_all_filled)
        
        df[f'{asset}_Close_pred'] = base_pred_all + residual_pred_all
        df[f'{asset}_Primary_Side_pred'] = np.where(df[f'{asset}_Close_pred'].diff() > 0, 1, -1)
        
        # Create a hybrid Series that merges actual prices (history) and predicted prices (future)
        df[f'{asset}_Close_hybrid'] = df[target_col].fillna(df[f'{asset}_Close_pred'])
        
        # Re-compute KAMA and Dist_KAMA for this asset based on hybrid close
        df[f'{asset}_KAMA_10_hybrid'] = compute_kama(df[f'{asset}_Close_hybrid'], n=10)
        df[f'{asset}_Dist_KAMA_hybrid'] = (df[f'{asset}_Close_hybrid'] / df[f'{asset}_KAMA_10_hybrid']) - 1
        
        # Save models
        os.makedirs('models', exist_ok=True)
        joblib.dump(base_model, f'models/unified_macro_{asset.lower()}_ridge.pkl')
        xgb_model.save_model(f'models/unified_macro_{asset.lower()}_xgb.json')
        print(f"Finished {asset}. Created hybrid features.")

    # ------------------ Step 3. Train and Predict Dependent Assets (Using Macro Features) ------------------
    print("\n=== Training Dependent Assets with Cross-Asset Macro Anchors ===")
    for asset in dependents:
        print(f"Processing Dependent Asset: {asset}...")
        
        # Base features (own features)
        features = [
            f'{asset}_Time_Index',
            f'{asset}_M2000_F12', f'{asset}_M2000_F24',
            f'{asset}_Spread_M2000_F24_F12',
            f'{asset}_Dist_KAMA'
        ]
        m1980_f12 = f'{asset}_M1980_F12'
        if m1980_f12 in df.columns:
            features.extend([m1980_f12, f'{asset}_M1980_F24', f'{asset}_Spread_M1980_F24_F12', f'{asset}_Spread_Consensus_F12', f'{asset}_Spread_Consensus_F24'])
            
        # Add Cross-Asset Macro Anchor features
        # We use the hybrid (continuous) version of the macro anchors
        for macro in anchors:
            features.extend([
                f'{macro}_Dist_KAMA_hybrid'
            ])
            
        # Target column
        target_col = f'{asset}_Close'
        
        # Train mask
        train_mask = df[target_col].notna() & df[features].notna().all(axis=1)
        X_train = df.loc[train_mask, features]
        y_train = df.loc[train_mask, target_col]
        
        # 1. Base Ridge Model
        base_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        base_model.fit(X_train, y_train)
        base_pred_train = base_model.predict(X_train)
        residuals = y_train - base_pred_train
        
        # 2. Residual XGBoost Model
        xgb_model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1)
        xgb_model.fit(X_train, residuals)
        
        # 3. Predict full horizon (including future)
        X_all_filled = df[features].ffill().fillna(0)
        base_pred_all = base_model.predict(X_all_filled)
        residual_pred_all = xgb_model.predict(X_all_filled)
        
        df[f'{asset}_Close_pred'] = base_pred_all + residual_pred_all
        df[f'{asset}_Primary_Side_pred'] = np.where(df[f'{asset}_Close_pred'].diff() > 0, 1, -1)
        
        # Save models
        joblib.dump(base_model, f'models/unified_macro_{asset.lower()}_ridge.pkl')
        xgb_model.save_model(f'models/unified_macro_{asset.lower()}_xgb.json')
        print(f"Finished {asset} with macro features.")

    # ------------------ Step 4. Train Meta-Classifiers for All 10 Assets ------------------
    print("\n=== Training Meta-Classifiers for All 10 Assets (Unified Macro) ===")
    all_assets = anchors + dependents
    
    for asset in all_assets:
        print(f"Training Meta-Classifier for {asset}...")
        
        # Define TBM target on actual Close price
        # Volatility col is Rolling_Vol_20
        df[f'{asset}_Meta_Target'] = triple_barrier_meta_labeling(
            df,
            price_col=f'{asset}_Close',
            side_col=f'{asset}_Primary_Side_pred',
            vol_col=f'{asset}_Rolling_Vol_20',
            t_horizon=12,
            pt_mult=2.0,
            sl_mult=2.0
        )
        
        # Features for meta-model
        meta_features = [
            f'{asset}_M2000_F12', f'{asset}_M2000_F24',
            f'{asset}_Spread_M2000_F24_F12',
            f'{asset}_Dist_KAMA'
        ]
        m1980_f12 = f'{asset}_M1980_F12'
        if m1980_f12 in df.columns:
            meta_features.extend([m1980_f12, f'{asset}_M1980_F24', f'{asset}_Spread_M1980_F24_F12', f'{asset}_Spread_Consensus_F12', f'{asset}_Spread_Consensus_F24'])
            
        # Add macro features to the meta-model as well!
        if asset in dependents:
            for macro in anchors:
                meta_features.extend([
                    f'{macro}_Dist_KAMA_hybrid'
                ])
                
        # Fill NaNs in features
        df[meta_features] = df[meta_features].ffill().fillna(0)
        
        # Train mask
        train_mask = df[f'{asset}_Meta_Target'].notna()
        X_train = df.loc[train_mask, meta_features]
        y_train = df.loc[train_mask, f'{asset}_Meta_Target']
        
        # Train XGBoost Classifier
        meta_model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, n_jobs=-1)
        meta_model.fit(X_train, y_train)
        
        # Predict probability of success
        X_all_filled = df[meta_features]
        df[f'{asset}_Meta_Probability_pred'] = meta_model.predict_proba(X_all_filled)[:, 1]
        
        # Optimize threshold
        best_threshold = 0.5
        best_f1 = -1
        y_true_train = y_train.values
        probs_train = df.loc[train_mask, f'{asset}_Meta_Probability_pred'].values
        
        for t in np.arange(0.40, 0.91, 0.01):
            y_pred_temp = (probs_train >= t).astype(int)
            score = f1_score(y_true_train, y_pred_temp, pos_label=1, zero_division=0)
            if score > best_f1:
                best_f1 = score
                best_threshold = t
                
        print(f"-> Best Threshold: {best_threshold:.2f}, In-Sample F1-Score: {best_f1*100:.2f}%")
        
        # Set final signal
        df[f'{asset}_Final_Signal_pred'] = np.where(
            df[f'{asset}_Meta_Probability_pred'] >= best_threshold,
            df[f'{asset}_Primary_Side_pred'],
            0
        )
        
        # Save threshold and model
        with open(f'models/unified_macro_{asset.lower()}_threshold.txt', 'w') as f_out:
            f_out.write(f"{best_threshold:.4f}\n")
        meta_model.save_model(f'models/unified_macro_{asset.lower()}_meta_xgb.json')
        
    # ------------------ Step 5. Save Final Aggregated Predictions ------------------
    # Keep only target prediction columns for saving
    out_cols = []
    for asset in all_assets:
        out_cols.extend([
            f'{asset}_Close_pred',
            f'{asset}_Primary_Side_pred',
            f'{asset}_Meta_Probability_pred',
            f'{asset}_Final_Signal_pred'
        ])
    
    out_df = df[out_cols]
    out_path = os.path.join(base_dir, 'scratch', 'unified_macro_predictions.csv')
    out_df.to_csv(out_path)
    print(f"\nUnified macro predictions saved to {out_path}")
    
if __name__ == '__main__':
    main()
