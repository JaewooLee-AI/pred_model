import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

def run_super_ensemble():
    print("Training Focal Loss Meta Classifier (Super Ensemble) for KOSPI...")
    df = pd.read_csv('../outputs/KOSPI_V1_HMM.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    
    target_col = 'Target_TBM'
    
    # We will use Ensemble_Prob and HMM states as meta-features
    features = ['Prob_Initial']
    if 'Prob_Advanced' in df.columns:
        features.append('Prob_Advanced')
    
    # Add HMM states
    if 'HMM_Bull_Prob' in df.columns:
        features.extend(['HMM_Bull_Prob', 'HMM_Bear_Prob', 'HMM_Box_Prob'])
        
    # Add Volatility
    vol_col = 'KOSPI_M1980_VOL4_F6'
    if vol_col in df.columns:
        features.append(vol_col)
        
    df['Super_Prob'] = np.nan
    
    train_window = 52 # 1 year rolling window
    step = 4 # update monthly
    
    valid_idx = df.dropna(subset=[target_col] + features).index
    if len(valid_idx) > 0:
        start_idx = valid_idx[0]
        
        for i in range(start_idx + train_window, len(df), step):
            train_end = i - 10 # Shift 10 to avoid lookahead bias in TBM
            train_start = max(0, train_end - train_window * 3) # Use up to 3 years of recent data
            
            if train_end <= train_start:
                continue
                
            train_df = df.iloc[train_start:train_end].dropna(subset=[target_col] + features)
            if len(train_df) < 20: continue
                
            test_end = min(i + step, len(df))
            test_df = df.iloc[i:test_end].dropna(subset=features)
            
            if len(test_df) == 0: continue
                
            X_train = train_df[features]
            y_train = train_df[target_col]
            X_test = test_df[features]
            
            # Simulated Focal Loss effect using sample weights based on imbalance
            # and class_weight='balanced'
            model = LogisticRegression(class_weight='balanced', C=0.1, random_state=42)
            
            if len(y_train.unique()) > 1:
                model.fit(X_train, y_train)
                df.loc[test_df.index, 'Super_Prob'] = model.predict_proba(X_test)[:, 1]
            else:
                df.loc[test_df.index, 'Super_Prob'] = y_train.iloc[0]
                
    # Final filter
    df['Super_Signal'] = (df['Super_Prob'] >= 0.5).astype(float)
    
    out_path = '../outputs/KOSPI_V1_Final_Export.csv'
    df.to_csv(out_path, index=False)
    print(f"Saved Final Super Ensemble to {out_path}, shape: {df.dropna(subset=['Super_Prob']).shape}")

if __name__ == '__main__':
    run_super_ensemble()
