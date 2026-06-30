import pandas as pd
import numpy as np
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

def run_meta_ensemble():
    print("Loading V9 Features and Pruned Lists...")
    df = pd.read_csv('../outputs/SP500_V9_Features.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    
    with open('../outputs/SP500_V9_Pruned_Track_A.txt', 'r') as f:
        track_a_features = [line.strip() for line in f if line.strip()]
        
    with open('../outputs/SP500_V9_Pruned_Track_B.txt', 'r') as f:
        track_b_features = [line.strip() for line in f if line.strip()]
        
    target_col = 'Target_KAMA'
    
    df['Prob_A'] = np.nan
    df['Prob_B'] = np.nan
    
    print("\n--- Running Walk-Forward Simulation for Track A ---")
    valid_a_idx = df.dropna(subset=[target_col] + track_a_features).index
    start_a = valid_a_idx[0]
    initial_train_size = 200
    step_size = 10
    
    for i in range(start_a + initial_train_size, len(df), step_size):
        train_df = df.iloc[:i].dropna(subset=[target_col] + track_a_features)
        if len(train_df) < 50: continue
        
        test_end = min(i + step_size, len(df))
        test_df = df.iloc[i:test_end].dropna(subset=track_a_features)
        if len(test_df) == 0: continue
            
        X_train = train_df[track_a_features]
        y_train = train_df[target_col]
        
        spw_a = len(y_train[y_train == 0]) / len(y_train[y_train == 1]) if len(y_train[y_train == 1]) > 0 else 1.0
        
        model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, 
                                 scale_pos_weight=spw_a, random_state=42)
        if len(y_train.unique()) > 1:
            model.fit(X_train, y_train)
            if i == start_a + initial_train_size:
                df.loc[train_df.index, 'Prob_A'] = model.predict_proba(X_train)[:, 1]
            preds = model.predict_proba(test_df[track_a_features])[:, 1]
        else:
            if i == start_a + initial_train_size:
                df.loc[train_df.index, 'Prob_A'] = y_train.iloc[0]
            preds = np.full(len(test_df), y_train.iloc[0])
            
        df.loc[test_df.index, 'Prob_A'] = preds

    print("\n--- Running Walk-Forward Simulation for Track B ---")
    valid_b_idx = df.dropna(subset=[target_col] + track_b_features).index
    if len(valid_b_idx) > 0:
        start_b = valid_b_idx[0]
        for i in range(start_b + initial_train_size, len(df), step_size):
            train_df = df.iloc[:i].dropna(subset=[target_col] + track_b_features)
            if len(train_df) < 50: continue
            
            test_end = min(i + step_size, len(df))
            test_df = df.iloc[i:test_end].dropna(subset=track_b_features)
            if len(test_df) == 0: continue
                
            X_train = train_df[track_b_features]
            y_train = train_df[target_col]
            
            spw_b = len(y_train[y_train == 0]) / len(y_train[y_train == 1]) if len(y_train[y_train == 1]) > 0 else 1.0
            
            model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, 
                                     scale_pos_weight=spw_b, random_state=42)
            if len(y_train.unique()) > 1:
                model.fit(X_train, y_train)
                if i == start_b + initial_train_size:
                    df.loc[train_df.index, 'Prob_B'] = model.predict_proba(X_train)[:, 1]
                preds = model.predict_proba(test_df[track_b_features])[:, 1]
            else:
                if i == start_b + initial_train_size:
                    df.loc[train_df.index, 'Prob_B'] = y_train.iloc[0]
                preds = np.full(len(test_df), y_train.iloc[0])
                
            df.loc[test_df.index, 'Prob_B'] = preds

    print("\n--- Blending Meta-Ensemble Predictions (PDF 7.3: Soft-Voting) ---")
    weight_a = 0.3
    weight_b = 0.7
    
    df['Meta_Prob'] = np.where(df['Prob_B'].isna(), df['Prob_A'], weight_a * df['Prob_A'] + weight_b * df['Prob_B'])
    df['Meta_Signal'] = (df['Meta_Prob'] >= 0.5).astype(float)
    
    out_df = df.dropna(subset=['Meta_Prob']).copy()
    out_file = '../outputs/SP500_V9_Advanced_Ensemble.csv'
    out_df.to_csv(out_file, index=False)
    print(f"Saved Meta-Ensemble predictions to {out_file}, shape: {out_df.shape}")

if __name__ == '__main__':
    run_meta_ensemble()
