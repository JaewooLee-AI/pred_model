import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

def run_meta_ensemble():
    print("Loading V5-NDQ Features for NASDAQ...")
    df = pd.read_csv('../outputs/NASDAQ_V5_Features.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    
    with open('../outputs/NASDAQ_V5_Pruned_Track_A.txt', 'r') as f:
        track_a_features = [line.strip() for line in f if line.strip()]
        
    with open('../outputs/NASDAQ_V5_Pruned_Track_B.txt', 'r') as f:
        track_b_features = [line.strip() for line in f if line.strip()]
        
    target_col = 'Target_KAMA'
    
    df['Prob_A'] = np.nan
    df['Prob_B'] = np.nan
    df['Meta_Prob'] = np.nan
    
    print("\n--- Running Walk-Forward Stacking Ensemble ---")
    valid_idx = df.dropna(subset=[target_col] + track_b_features + ['10YUSB_Close_Frac']).index
    if len(valid_idx) == 0:
        print("Error: No valid data found.")
        return
        
    start_idx = valid_idx[0]
    initial_train_size = 200
    step_size = 10
    
    for i in range(start_idx + initial_train_size, len(df), step_size):
        train_df = df.iloc[:i].dropna(subset=[target_col] + track_b_features + ['10YUSB_Close_Frac'])
        if len(train_df) < 100: continue
        
        test_end = min(i + step_size, len(df))
        test_df = df.iloc[i:test_end].dropna(subset=track_b_features + ['10YUSB_Close_Frac'])
        if len(test_df) == 0: continue
            
        # 1. Stacking Split (80% Base, 20% Meta)
        split_idx = int(len(train_df) * 0.8)
        base_train = train_df.iloc[:split_idx]
        meta_train = train_df.iloc[split_idx:]
        
        if len(np.unique(base_train[target_col])) < 2 or len(np.unique(meta_train[target_col])) < 2:
            # Fallback if only 1 class in split
            df.loc[test_df.index, 'Prob_A'] = train_df[target_col].iloc[-1]
            df.loc[test_df.index, 'Prob_B'] = train_df[target_col].iloc[-1]
            df.loc[test_df.index, 'Meta_Prob'] = train_df[target_col].iloc[-1]
            continue
            
        # 2. Train Base Models on 80%
        model_a = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
        model_a.fit(base_train[track_a_features], base_train[target_col])
        
        model_b = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
        model_b.fit(base_train[track_b_features], base_train[target_col])
        
        # 3. Generate Meta-Train Features
        meta_prob_a = model_a.predict_proba(meta_train[track_a_features])[:, 1]
        meta_prob_b = model_b.predict_proba(meta_train[track_b_features])[:, 1]
        meta_10y = meta_train['10YUSB_Close_Frac'].values
        
        X_meta = np.column_stack((meta_prob_a, meta_prob_b, meta_10y))
        y_meta = meta_train[target_col].values
        
        # 4. Train Meta-Learner
        meta_model = LogisticRegression()
        meta_model.fit(X_meta, y_meta)
        
        # 5. Retrain Base Models on 100% of train data for maximum accuracy
        model_a_full = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
        model_a_full.fit(train_df[track_a_features], train_df[target_col])
        
        model_b_full = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
        model_b_full.fit(train_df[track_b_features], train_df[target_col])
        
        # 6. Predict on Test Set
        test_prob_a = model_a_full.predict_proba(test_df[track_a_features])[:, 1]
        test_prob_b = model_b_full.predict_proba(test_df[track_b_features])[:, 1]
        test_10y = test_df['10YUSB_Close_Frac'].values
        
        df.loc[test_df.index, 'Prob_A'] = test_prob_a
        df.loc[test_df.index, 'Prob_B'] = test_prob_b
        
        X_test_meta = np.column_stack((test_prob_a, test_prob_b, test_10y))
        test_meta_prob = meta_model.predict_proba(X_test_meta)[:, 1]
        
        df.loc[test_df.index, 'Meta_Prob'] = test_meta_prob

    print("\n--- Finalizing Predictions ---")
    df['Meta_Signal'] = (df['Meta_Prob'] >= 0.5).astype(float)
    
    out_df = df.dropna(subset=['Meta_Prob']).copy()
    out_file = '../outputs/NASDAQ_V5_Meta_Ensemble.csv'
    out_df.to_csv(out_file, index=False)
    print(f"Saved Meta-Ensemble predictions to {out_file}, shape: {out_df.shape}")

if __name__ == '__main__':
    run_meta_ensemble()
