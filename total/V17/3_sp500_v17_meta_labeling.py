import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings('ignore')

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
    df = pd.read_csv('outputs/sp500_v17_hybrid_primary.csv', index_col='Date', parse_dates=True)
    
    print("Applying Triple Barrier Meta-Labeling...")
    df['Meta_Target'] = triple_barrier_meta_labeling(
        df, 
        price_col='SP500_Close', 
        side_col='Primary_Side',
        t_horizon=12, 
        pt_mult=2.0, 
        sl_mult=2.0
    )
    
    counts = df['Meta_Target'].value_counts(dropna=False)
    print("Meta Label Distribution (1=Success, 0=Fail):")
    print(counts)
    
    meta_features = [
        'SP500_M1980_F12', 'SP500_M1980_F24',
        'SP500_M2000_F12', 'SP500_M2000_F24',
        'Spread_M1980_F24_F12', 'Spread_M2000_F24_F12',
        'Spread_Consensus_F12', 'Spread_Consensus_F24',
        'Dist_KAMA',
        'External_PRED', 'PRED_Slope', 'PRED_Accel'
    ]
    
    df[meta_features] = df[meta_features].ffill().fillna(0)
    
    train_mask = df['Meta_Target'].notna()
    X_train = df.loc[train_mask, meta_features]
    y_train = df.loc[train_mask, 'Meta_Target']
    
    print("Training Meta Model (XGBoost Classifier)...")
    meta_model = xgb.XGBClassifier(
        n_estimators=100, 
        max_depth=3, 
        learning_rate=0.05, 
        random_state=42,
        n_jobs=-1
    )
    meta_model.fit(X_train, y_train)
    
    X_all_filled = df[meta_features]
    prob_success = meta_model.predict_proba(X_all_filled)[:, 1]
    df['Meta_Probability'] = prob_success
    
    print("Optimizing threshold...")
    best_threshold = 0.5
    best_f1 = -1
    
    y_true_train = y_train.values
    probs_train = df.loc[train_mask, 'Meta_Probability'].values
    
    for t in np.arange(0.40, 0.91, 0.01):
        y_pred_temp = (probs_train >= t).astype(int)
        score = f1_score(y_true_train, y_pred_temp, pos_label=1, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = t
            
    print(f"Optimized Meta Threshold: {best_threshold:.2f}")
    print(f"Historical In-Sample F1-Score of Success: {best_f1*100:.2f}%")
    
    df['Final_Signal'] = np.where(df['Meta_Probability'] >= best_threshold, df['Primary_Side'], 0)
    
    df.to_csv('outputs/sp500_v17_final.csv')
    print("Meta labeling complete. Saved to outputs/sp500_v17_final.csv")
    
    os.makedirs('models', exist_ok=True)
    with open('models/meta_threshold.txt', 'w') as f:
        f.write(f"{best_threshold:.4f}\n")
    meta_model.save_model('models/sp500_v17_meta_xgb.json')

if __name__ == '__main__':
    main()
