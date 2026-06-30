import pandas as pd
import numpy as np
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

def focal_loss_obj(y_pred, dtrain):
    """
    Custom Focal Loss Objective for XGBoost
    """
    y_true = dtrain.get_label()
    gamma = 2.0
    p = 1.0 / (1.0 + np.exp(-y_pred))
    
    p_t = np.where(y_true == 1, p, 1 - p)
    modulating_factor = np.power(1 - p_t, gamma)
    
    grad = (p - y_true) * modulating_factor
    hess = p * (1 - p) * modulating_factor + 1e-6
    return grad, hess

def focal_loss_metric(y_pred, dtrain):
    y_true = dtrain.get_label()
    p = 1.0 / (1.0 + np.exp(-y_pred))
    gamma = 2.0
    loss = -y_true * np.power(1-p, gamma) * np.log(p + 1e-9) - (1-y_true) * np.power(p, gamma) * np.log(1-p + 1e-9)
    return 'focal_loss', np.mean(loss)

def run_advanced_models():
    print("V8 Advanced Models (Track A/B) with Focal Loss...")
    df = pd.read_csv('../outputs/SP500_V8_Features_TS.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    
    # We will use Target_TS (Trend Scanning) as our primary target for V8
    target_col = 'Target_TS'
    
    df['Prob_A'] = np.nan
    df['Prob_B'] = np.nan
    
    feat_A = [c for c in df.columns if 'M1980' in c and c not in ['Date']]
    feat_B = [c for c in df.columns if ('M1980' in c or 'M2000' in c) and c not in ['Date']]
    feat_B += [c for c in df.columns if 'Spread' in c]
    
    # Ensure HMM Bull Prob and Vol Z Score are ready if needed
    # Actually, let's just train
    valid_idx = df.dropna(subset=[target_col]).index
    start_year = df.loc[valid_idx[0], 'Date'].year
    
    # Walk-Forward Training
    initial_train_size = 52
    step_size = 10
    
    print(f"Training Track A (Macro Anchor) from {start_year}...")
    for i in range(initial_train_size, len(df), step_size):
        train_end = i
        train_df = df.iloc[:train_end].dropna(subset=[target_col] + feat_A)
        if len(train_df) < 50: continue
            
        test_end = min(i + step_size, len(df))
        test_df = df.iloc[i:test_end].dropna(subset=feat_A)
        if len(test_df) == 0: continue
            
        X_train, y_train = train_df[feat_A], train_df[target_col]
        X_test = test_df[feat_A]
        
        spw = len(y_train[y_train==0]) / len(y_train[y_train==1]) if len(y_train[y_train==1]) > 0 else 1.0
        
        # We use standard fit with custom obj
        dtrain = xgb.DMatrix(X_train, label=y_train)
        dtest = xgb.DMatrix(X_test)
        
        params = {
            'max_depth': 3,
            'learning_rate': 0.05,
            'scale_pos_weight': spw,
            'seed': 42
        }
        
        bst = xgb.train(params, dtrain, num_boost_round=100, obj=focal_loss_obj)
        
        preds_margin = bst.predict(dtest)
        preds_prob = 1.0 / (1.0 + np.exp(-preds_margin))
        
        df.loc[test_df.index, 'Prob_A'] = preds_prob
        
    print(f"Training Track B (Micro Dynamics) from 2008...")
    track_b_start_idx = df[df['Date'].dt.year >= 2008].index.min()
    
    if pd.notna(track_b_start_idx):
        for i in range(track_b_start_idx + initial_train_size, len(df), step_size):
            train_end = i
            train_df = df.iloc[track_b_start_idx:train_end].dropna(subset=[target_col] + feat_B)
            if len(train_df) < 50: continue
                
            test_end = min(i + step_size, len(df))
            test_df = df.iloc[i:test_end].dropna(subset=feat_B)
            if len(test_df) == 0: continue
                
            X_train, y_train = train_df[feat_B], train_df[target_col]
            X_test = test_df[feat_B]
            
            spw = len(y_train[y_train==0]) / len(y_train[y_train==1]) if len(y_train[y_train==1]) > 0 else 1.0
            
            dtrain = xgb.DMatrix(X_train, label=y_train)
            dtest = xgb.DMatrix(X_test)
            
            params = {
                'max_depth': 3,
                'learning_rate': 0.05,
                'scale_pos_weight': spw,
                'seed': 42
            }
            
            bst = xgb.train(params, dtrain, num_boost_round=100, obj=focal_loss_obj)
            
            preds_margin = bst.predict(dtest)
            preds_prob = 1.0 / (1.0 + np.exp(-preds_margin))
            
            df.loc[test_df.index, 'Prob_B'] = preds_prob
            
    df.to_csv('../outputs/SP500_V8_Advanced_Models.csv', index=False)
    print("V8 Advanced Models Complete.")

if __name__ == '__main__':
    run_advanced_models()
