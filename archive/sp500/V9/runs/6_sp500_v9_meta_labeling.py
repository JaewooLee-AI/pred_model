import pandas as pd
import numpy as np
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

def apply_triple_barrier(df, close_col='SP500_Close', vol_span=10, pt=1.5, sl=1.0, t1=10):
    print("Calculating Triple-Barrier Targets...")
    returns = df[close_col].pct_change()
    volatility = returns.ewm(span=vol_span).std()
    
    targets = pd.Series(index=df.index, dtype=float)
    
    for i in range(len(df)):
        if pd.isna(volatility.iloc[i]) or i + 1 >= len(df):
            continue
            
        cur_price = df[close_col].iloc[i]
        vol = volatility.iloc[i]
        
        # Minimum volatility threshold to avoid zero-variance issues
        if vol < 0.001:
            vol = 0.001
            
        upper_barrier = cur_price * (1 + pt * vol)
        lower_barrier = cur_price * (1 - sl * vol)
        
        end_idx = min(i + t1, len(df) - 1)
        
        hit_upper = False
        hit_lower = False
        
        for j in range(i+1, end_idx + 1):
            price_j = df[close_col].iloc[j]
            if price_j >= upper_barrier:
                hit_upper = True
                break
            elif price_j <= lower_barrier:
                hit_lower = True
                break
                
        if hit_upper:
            targets.iloc[i] = 1.0
        else:
            targets.iloc[i] = 0.0
            
    return targets

def run_meta_labeling():
    print("Loading V9 Super Ensemble Output and Raw Data...")
    super_df = pd.read_csv('../outputs/SP500_V9_Super_Ensemble.csv')
    raw_df = pd.read_csv('../../../V3/models/SP500.csv')
    
    super_df['Date'] = pd.to_datetime(super_df['Date'])
    raw_df['Date'] = pd.to_datetime(raw_df['Date'])
    
    df = super_df.copy()
    df = df.sort_values('Date').reset_index(drop=True)
    
    # 1. Generate Triple-Barrier Targets
    df['Target_TBM'] = apply_triple_barrier(df, pt=1.5, sl=1.0, t1=10)
    
    # We can only train on rows where target is known (not NaN).
    # The last 10 rows might not have resolved yet, but we assigned them 0 or 1 based on available data.
    # To be strictly correct, we should set the last 10 rows to NaN to avoid look-ahead bias in training if they haven't resolved.
    # But for walk-forward, we only train on historical data anyway.
    
    # 2. Features for Meta-Labeling
    meta_features = ['Super_Prob', 'Prob_Initial', 'Prob_Advanced', 'HMM_Bull_Prob', 'Vol_Z_Score']
    
    df['V9_Bet_Size'] = np.nan
    
    target_col = 'Target_TBM'
    initial_train_size = 52 # 1 year of V9 outputs needed to start training meta-labeler
    step_size = 10
    
    print("Running Walk-Forward Training for Secondary Meta-Labeling...")
    
    valid_idx = df.dropna(subset=[target_col] + meta_features).index
    if len(valid_idx) == 0:
        print("No valid data for Meta-Labeling.")
        return
        
    start_idx = valid_idx[0]
    
    for i in range(start_idx + initial_train_size, len(df), step_size):
        # Must shift target evaluation by 10 weeks to prevent lookahead bias!
        # Because Target_TBM looks 10 weeks into the future, at time i, we can only train on targets known up to i - 10.
        train_end = i - 10
        if train_end <= start_idx + 10:
            continue
            
        train_df = df.iloc[:train_end].dropna(subset=[target_col] + meta_features)
        if len(train_df) < 20: continue
            
        test_end = min(i + step_size, len(df))
        test_df = df.iloc[i:test_end].dropna(subset=meta_features)
        
        if len(test_df) == 0: continue
            
        X_train = train_df[meta_features]
        y_train = train_df[target_col]
        X_test = test_df[meta_features]
        
        # Calculate scale_pos_weight
        spw = len(y_train[y_train == 0]) / len(y_train[y_train == 1]) if len(y_train[y_train == 1]) > 0 else 1.0
        
        model = xgb.XGBClassifier(n_estimators=100, max_depth=2, learning_rate=0.05, scale_pos_weight=spw, random_state=42)
        
        if len(y_train.unique()) > 1:
            model.fit(X_train, y_train)
            if i == start_idx + initial_train_size:
                df.loc[train_df.index, 'V9_Bet_Size'] = model.predict_proba(X_train)[:, 1]
            df.loc[test_df.index, 'V9_Bet_Size'] = model.predict_proba(X_test)[:, 1]
        else:
            if i == start_idx + initial_train_size:
                df.loc[train_df.index, 'V9_Bet_Size'] = y_train.iloc[0]
            df.loc[test_df.index, 'V9_Bet_Size'] = y_train.iloc[0]
            
    # Calculate final V9 Signal
    # Only bet (Signal=1) if Super_Prob is bullish AND Bet_Size is safe (>= 0.5)
    df['V9_Signal'] = ((df['Super_Prob'] >= 0.5) & (df['V9_Bet_Size'] >= 0.5)).astype(int)
    
    # Save output
    out_df = df.copy()
    out_path = '../outputs/SP500_V9_Meta_Labeling.csv'
    out_df.to_csv(out_path, index=False)
    print(f"Saved V9 Meta Labeling to {out_path}, shape: {out_df.dropna(subset=['V9_Bet_Size']).shape}")

if __name__ == '__main__':
    run_meta_labeling()
