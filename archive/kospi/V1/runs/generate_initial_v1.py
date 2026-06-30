import pandas as pd
import numpy as np
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

def apply_triple_barrier(df, close_col='KOSPI_Close', vol_col='KOSPI_M1980_VOL4_F6', pt=1.5, sl=1.0, t1=10):
    print("Calculating Triple-Barrier Targets (PT=1.5, SL=1.0)...")
    targets = pd.Series(index=df.index, dtype=float)
    
    for i in range(len(df)):
        cur_price = df[close_col].iloc[i]
        
        # Volatility index is provided in the CSV as KOSPI_M1980_VOL4_F6
        # Let's scale it as a percentage if it's not already. 
        # Typically VOL4 is an annualized or weekly volatility proxy.
        # We will use EWMA of returns as a fallback if the given feature is missing or we just calculate it directly to be safe.
        
        # Safe fallback: calculate rolling 10-week EWMA volatility on the fly to ensure accuracy
        vol_span = 10
        returns = df[close_col].pct_change()
        volatility = returns.ewm(span=vol_span).std()
        
        if pd.isna(volatility.iloc[i]) or i + 1 >= len(df):
            continue
            
        vol = volatility.iloc[i]
        if vol < 0.001: vol = 0.001
            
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
            # hit_lower or timeout -> 0 (fail)
            targets.iloc[i] = 0.0
            
    return targets

def run_initial_v1():
    print("Generating Initial V1 Predictions (Track A)...")
    df = pd.read_csv('../../../V3/models/KOSPI.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Generate Target
    df['Target_TBM'] = apply_triple_barrier(df)
    
    # Select M1980 features only for Track A
    m1980_features = [c for c in df.columns if 'M1980' in c]
    
    df['Meta_Prob'] = np.nan
    
    target_col = 'Target_TBM'
    features = m1980_features
    
    initial_train_size = 52 # 1 year
    step_size = 12 # update quarterly
    
    print("Running Walk-Forward Simulation for Track A...")
    
    valid_idx = df.dropna(subset=[target_col] + features).index
    if len(valid_idx) == 0:
        print("Error: No valid data.")
        return
        
    start_idx = valid_idx[0]
    
    for i in range(start_idx + initial_train_size, len(df), step_size):
        # Prevent look-ahead bias by shifting training end by t1=10 weeks
        train_end = i - 10
        if train_end <= start_idx + 10:
            continue
            
        train_df = df.iloc[:train_end].dropna(subset=[target_col] + features)
        if len(train_df) < 20: continue
            
        test_end = min(i + step_size, len(df))
        test_df = df.iloc[i:test_end].dropna(subset=features)
        
        if len(test_df) == 0: continue
            
        X_train = train_df[features]
        y_train = train_df[target_col]
        X_test = test_df[features]
        
        # Calculate scale_pos_weight
        spw = len(y_train[y_train == 0]) / len(y_train[y_train == 1]) if len(y_train[y_train == 1]) > 0 else 1.0
        
        model = xgb.XGBClassifier(
            n_estimators=100, 
            max_depth=3, 
            learning_rate=0.05, 
            scale_pos_weight=spw, 
            random_state=42
        )
        
        if len(y_train.unique()) > 1:
            model.fit(X_train, y_train)
            df.loc[test_df.index, 'Meta_Prob'] = model.predict_proba(X_test)[:, 1]
        else:
            df.loc[test_df.index, 'Meta_Prob'] = y_train.iloc[0]
            
    df['Meta_Signal'] = (df['Meta_Prob'] >= 0.5).astype(float)
    
    out_df = df[['Date', 'KOSPI_Close', 'Target_TBM', 'Meta_Prob', 'Meta_Signal'] + m1980_features]
    out_path = '../outputs/KOSPI_V1_Initial_Ensemble.csv'
    out_df.to_csv(out_path, index=False)
    print(f"Saved Initial V1 to {out_path}, shape: {out_df.dropna(subset=['Meta_Prob']).shape}")

if __name__ == '__main__':
    run_initial_v1()
