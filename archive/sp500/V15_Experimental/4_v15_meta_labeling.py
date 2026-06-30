import pandas as pd
import numpy as np
import xgboost as xgb
import os

def triple_barrier_meta_labeling(df, price_col='SP500_Close', side_col='Primary_Side', t_horizon=12, vol_window=20, pt_mult=2.0, sl_mult=2.0):
    prices = df[price_col].values
    sides = df[side_col].values
    returns = df[price_col].pct_change()
    volatility = returns.rolling(window=vol_window).std().values
    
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
    df = pd.read_csv('outputs/sp500_v15_hybrid_primary.csv', index_col='Date', parse_dates=True)
    
    # 1. Generate Meta Labels using Triple Barrier
    print("Applying Triple Barrier Meta-Labeling...")
    df['Meta_Target'] = triple_barrier_meta_labeling(
        df, 
        price_col='SP500_Close', 
        side_col='Primary_Side',
        t_horizon=12, 
        vol_window=20, 
        pt_mult=2.0, 
        sl_mult=2.0
    )
    
    counts = df['Meta_Target'].value_counts(dropna=False)
    print("Meta Label Distribution (1=Success, 0=Fail):")
    print(counts)
    
    # 2. Train Meta Model
    meta_features = [
        'SP500_M1980_F6', 'SP500_M2000_F6', 'SP500_M1980_VOL4_F6'
    ]
    
    train_mask = df['Meta_Target'].notna() & df[meta_features].notna().all(axis=1)
    X_train = df.loc[train_mask, meta_features]
    y_train = df.loc[train_mask, 'Meta_Target']
    
    meta_model = xgb.XGBClassifier(
        n_estimators=100, 
        max_depth=3, 
        learning_rate=0.05, 
        random_state=42
    )
    
    meta_model.fit(X_train, y_train)
    
    # Predict Probability of Success
    X_all_filled = df[meta_features].ffill().fillna(0)
    
    prob_success = meta_model.predict_proba(X_all_filled)[:, 1]
    
    df['Meta_Probability'] = prob_success
    
    # Nullify probabilities where features are NaN
    df.loc[df[meta_features].isna().any(axis=1), 'Meta_Probability'] = np.nan
    
    df.to_csv('outputs/sp500_v15_final.csv')
    print("Meta labeling and secondary model complete. Saved to outputs/sp500_v15_final.csv")
    
if __name__ == '__main__':
    main()
