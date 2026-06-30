import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score
import time
import os

def run_f6_price_xgb(model_type):
    print(f"\n--- Running SP500 Price {model_type} F6 with VOL features ---")
    start_time = time.time()
    
    input_file = f'docs/SP500_{model_type}.csv'
    output_file = f'output/SP500_{model_type}_F6.csv'
    target_col = 'SP500_Close'
    repeats = 50
    
    try:
        df = pd.read_csv(input_file, index_col='Date', parse_dates=True)
    except Exception as e:
        print(f"Error reading {input_file}: {e}")
        return
        
    df = df.sort_index()
    
    # Check if we need generic Close or prefixed SP500_Close
    if target_col not in df.columns and 'Close' in df.columns:
        target_col = 'Close'
        
    # Verify VOL features exist
    features = [
        target_col, 
        target_col.replace('Close', 'Open'), 
        target_col.replace('Close', 'High'), 
        target_col.replace('Close', 'Low'), 
        target_col.replace('Close', 'Volume'), 
        'SP500_VOL_12_Close', 'SP500_VOL_12_Open'
    ]
    actual_features = [f for f in features if f in df.columns]
    print(f"Using features: {actual_features}")
    
    # Target: Future 50w trajectory of Close
    # We want to predict if Close price 50 weeks from now is higher than current Close
    df['Future_Close_50w'] = df[target_col].shift(-50)
    df['Target_Up'] = (df['Future_Close_50w'] > df[target_col]).astype(int)
    
    # Drop NaNs at the end caused by shift
    model_df = df.dropna(subset=['Future_Close_50w', target_col] + actual_features).copy()
    
    if len(model_df) < 100:
        print("Not enough data to train.")
        return
        
    # Split: Train up to 2020, Test 2020-2025
    train_df = model_df[model_df.index < '2020-01-01']
    test_df = model_df[model_df.index >= '2020-01-01']
    
    X_train = train_df[actual_features]
    y_train = train_df['Target_Up']
    X_test = test_df[actual_features]
    y_test = test_df['Target_Up']
    
    X_all = model_df[actual_features]
    print(f"Train set: {len(X_train)}, Test set: {len(X_test)}, Total: {len(X_all)}")
    
    all_scores_sum = np.zeros(len(X_all))
    valid_repeats = 0
    
    for i in range(repeats):
        model = xgb.XGBClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=i,
            eval_metric='logloss',
            use_label_encoder=False
        )
        model.fit(X_train, y_train)
        
        # Hard Voting (0 or 1)
        preds_all = model.predict(X_all) 
        all_scores_sum += preds_all
        valid_repeats += 1
        
    final_scores = (all_scores_sum / valid_repeats) * 100.0
    model_df['F6'] = final_scores.astype(int)
    
    # Save output (Date, F6) just like the original pipeline
    output_df = model_df[['F6']]
    output_df.to_csv(output_file)
    print(f"Saved M1980/M2000 Price F6 output to {output_file}")
    
    if len(test_df) > 0:
        test_scores = final_scores[len(train_df):]
        try:
            auc = roc_auc_score(y_test, test_scores)
            print(f"Price POC Test ROC-AUC (2020+): {auc:.4f}")
        except ValueError:
            print("Cannot calculate ROC-AUC")
            
    print(f"Finished {model_type} Price F6 in {time.time() - start_time:.1f}s")
    return output_df

def run_price_pipeline():
    print("=== STARTING SUPER-FAST XGBOOST PRICE F6 PIPELINE ===")
    out_1980 = run_f6_price_xgb('M1980')
    out_2000 = run_f6_price_xgb('M2000')
    
    print("\n--- Merging F6 Scores into SP500 Master ---")
    master_df = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)
    
    if 'M1980_F6' in master_df.columns: master_df = master_df.drop(columns=['M1980_F6'])
    if 'M2000_F6' in master_df.columns: master_df = master_df.drop(columns=['M2000_F6'])
    if 'SP500_M1980_F6' in master_df.columns: master_df = master_df.drop(columns=['SP500_M1980_F6'])
    if 'SP500_M2000_F6' in master_df.columns: master_df = master_df.drop(columns=['SP500_M2000_F6'])
    
    # Use asset prefix for the price scores as well for consistency
    out_1980 = out_1980.rename(columns={'F6': 'SP500_M1980_F6'})
    out_2000 = out_2000.rename(columns={'F6': 'SP500_M2000_F6'})
    
    merged_df = master_df.join(out_1980, how='left')
    merged_df = merged_df.join(out_2000, how='left')
    
    merged_df['SP500_M1980_F6'] = merged_df['SP500_M1980_F6'].ffill()
    merged_df['SP500_M2000_F6'] = merged_df['SP500_M2000_F6'].ffill()
    
    merged_df.to_csv('output/SP500.csv')
    print("SUCCESS: F6 Price columns updated with VOL features in output/SP500.csv")

if __name__ == '__main__':
    run_price_pipeline()
