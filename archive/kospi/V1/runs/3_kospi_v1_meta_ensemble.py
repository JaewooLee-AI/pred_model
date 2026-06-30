import pandas as pd
import numpy as np
import xgboost as xgb
import json
import warnings
warnings.filterwarnings('ignore')

def run_meta_ensemble():
    print("Loading KOSPI V1 Features and Pruned List...")
    df = pd.read_csv('../outputs/KOSPI_V1_Features.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    
    with open('kospi_v1_pruned_track_b.json', 'r') as f:
        pruned_features = json.load(f)
        
    df['Prob_Initial'] = df['Meta_Prob']
    df['Prob_Advanced'] = np.nan
    
    target_col = 'Target_TBM'
    features = pruned_features
    
    initial_train_size = 52 # 1 year
    step_size = 12
    
    print("Running Walk-Forward Simulation for Track B...")
    
    valid_idx = df.dropna(subset=[target_col] + features).index
    if len(valid_idx) > 0:
        start_idx = valid_idx[0]
        
        for i in range(start_idx + initial_train_size, len(df), step_size):
            train_end = i - 10 # Shift by 10 to prevent look-ahead bias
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
            
            spw = len(y_train[y_train == 0]) / len(y_train[y_train == 1]) if len(y_train[y_train == 1]) > 0 else 1.0
            
            model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, scale_pos_weight=spw, random_state=42)
            
            if len(y_train.unique()) > 1:
                model.fit(X_train, y_train)
                df.loc[test_df.index, 'Prob_Advanced'] = model.predict_proba(X_test)[:, 1]
            else:
                df.loc[test_df.index, 'Prob_Advanced'] = y_train.iloc[0]
                
    print("Blending Two-Track Meta-Ensemble (Soft-Voting)...")
    
    df['Ensemble_Prob'] = np.nan
    
    # 70% Track B, 30% Track A
    mask_both = df['Prob_Initial'].notna() & df['Prob_Advanced'].notna()
    df.loc[mask_both, 'Ensemble_Prob'] = 0.3 * df.loc[mask_both, 'Prob_Initial'] + 0.7 * df.loc[mask_both, 'Prob_Advanced']
    
    # Fallback logic
    mask_only_a = df['Prob_Initial'].notna() & df['Prob_Advanced'].isna()
    df.loc[mask_only_a, 'Ensemble_Prob'] = df.loc[mask_only_a, 'Prob_Initial']
    
    df['Meta_Signal'] = (df['Ensemble_Prob'] >= 0.5).astype(float)
    
    out_df = df.copy()
    out_path = '../outputs/KOSPI_V1_Advanced_Ensemble.csv'
    out_df.to_csv(out_path, index=False)
    print(f"Saved Meta-Ensemble predictions to {out_path}, shape: {out_df.dropna(subset=['Ensemble_Prob']).shape}")

if __name__ == '__main__':
    run_meta_ensemble()
