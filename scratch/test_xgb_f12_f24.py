import pandas as pd
import numpy as np
import xgboost as xgb
import time
import os

def run_test_xgb(model_type, timeframe_weeks):
    print(f"\n--- [SANDBOX] Running SP500 Price {model_type} F{timeframe_weeks} (XGB) ---")
    start_time = time.time()
    
    input_file = f'docs/SP500_{model_type}.csv'
    target_col = 'SP500_Close'
    repeats = 50
    
    df = pd.read_csv(input_file, index_col='Date', parse_dates=True).sort_index()
    if target_col not in df.columns and 'Close' in df.columns:
        target_col = 'Close'
        
    features = [
        target_col, 
        target_col.replace('Close', 'Open'), 
        target_col.replace('Close', 'High'), 
        target_col.replace('Close', 'Low'), 
        target_col.replace('Close', 'Volume'), 
        'SP500_VOL_12_Close', 'SP500_VOL_12_Open'
    ]
    actual_features = [f for f in features if f in df.columns]
    
    # Target: Future trajectory of Close based on timeframe
    df[f'Future_Close_{timeframe_weeks}w'] = df[target_col].shift(-timeframe_weeks)
    df['Target_Up'] = (df[f'Future_Close_{timeframe_weeks}w'] > df[target_col]).astype(int)
    
    model_df = df.dropna(subset=[f'Future_Close_{timeframe_weeks}w', target_col] + actual_features).copy()
    
    train_df = model_df[model_df.index < '2020-01-01']
    X_train = train_df[actual_features]
    y_train = train_df['Target_Up']
    
    X_all = model_df[actual_features]
    
    all_scores_sum = np.zeros(len(X_all))
    valid_repeats = 0
    
    for i in range(repeats):
        model = xgb.XGBClassifier(
            n_estimators=100, learning_rate=0.05, max_depth=3,
            subsample=0.8, colsample_bytree=0.8, random_state=i,
            eval_metric='logloss', use_label_encoder=False
        )
        model.fit(X_train, y_train)
        
        preds_all = model.predict(X_all) # Hard Voting
        all_scores_sum += preds_all
        valid_repeats += 1
        
    final_scores = (all_scores_sum / valid_repeats) * 100.0
    
    # Return series containing only the Date index and score
    res = pd.Series(final_scores.astype(int), index=model_df.index, name=f'XGB_F{timeframe_weeks}')
    print(f"Finished F{timeframe_weeks} in {time.time() - start_time:.1f}s")
    return res

if __name__ == '__main__':
    print("=== STARTING XGBOOST F12 & F24 SANDBOX ===")
    
    # We will test M2000 as requested for comparison
    model = 'M2000'
    f12_series = run_test_xgb(model, 12)
    f24_series = run_test_xgb(model, 24)
    
    # Merge and save safely into scratch, NOT output/
    test_df = pd.DataFrame(index=f12_series.index)
    test_df = test_df.join(f12_series).join(f24_series)
    
    out_path = 'scratch/TEST_XGB_M2000.csv'
    test_df.to_csv(out_path)
    print(f"SUCCESS: Sandbox scores saved to {out_path}")
