import pandas as pd
import numpy as np
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

def apply_triple_barrier(df, close_col='SP500_Close', vol_span=10, pt=1.5, sl=1.0, t1=10):
    returns = df[close_col].pct_change()
    volatility = returns.ewm(span=vol_span).std()
    
    targets = pd.Series(index=df.index, dtype=float)
    
    for i in range(len(df)):
        if pd.isna(volatility.iloc[i]) or i + 1 >= len(df):
            continue
            
        cur_price = df[close_col].iloc[i]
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
            targets.iloc[i] = 0.0
            
    return targets

def focal_loss_obj(y_pred, dtrain):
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

def run_triple_barrier():
    print("V8 Triple-Barrier Meta Labeling with Focal Loss...")
    df = pd.read_csv('../outputs/SP500_V8_Meta_Toggling.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.replace([np.inf, -np.inf], np.nan)
    
    df['Target_TBM'] = apply_triple_barrier(df, pt=1.5, sl=1.0, t1=10)
    
    meta_features = ['V8_Super_Prob', 'Prob_A', 'Prob_B', 'HMM_Bull_Prob', 'Vol_Z_Score', 'TS_t_value']
    
    df['V8_Bet_Size'] = np.nan
    target_col = 'Target_TBM'
    initial_train_size = 52
    step_size = 10
    
    valid_idx = df.dropna(subset=[target_col] + meta_features).index
    if len(valid_idx) == 0:
        print("No valid data for Meta-Labeling.")
        return
        
    start_idx = valid_idx[0]
    
    for i in range(start_idx + initial_train_size, len(df), step_size):
        train_end = i - 10
        if train_end <= start_idx + 10:
            continue
            
        train_df = df.iloc[:train_end].dropna(subset=[target_col] + meta_features)
        if len(train_df) < 20: continue
            
        test_end = min(i + step_size, len(df))
        test_df = df.iloc[i:test_end].dropna(subset=meta_features)
        if len(test_df) == 0: continue
            
        X_train, y_train = train_df[meta_features], train_df[target_col]
        X_test = test_df[meta_features]
        
        spw = len(y_train[y_train == 0]) / len(y_train[y_train == 1]) if len(y_train[y_train == 1]) > 0 else 1.0
        
        if len(y_train.unique()) > 1:
            dtrain = xgb.DMatrix(X_train, label=y_train)
            dtest = xgb.DMatrix(X_test)
            
            params = {
                'max_depth': 2,
                'learning_rate': 0.05,
                'scale_pos_weight': spw,
                'seed': 42
            }
            
            bst = xgb.train(params, dtrain, num_boost_round=100, obj=focal_loss_obj)
            preds_margin = bst.predict(dtest)
            preds_prob = 1.0 / (1.0 + np.exp(-preds_margin))
            
            df.loc[test_df.index, 'V8_Bet_Size'] = preds_prob
        else:
            df.loc[test_df.index, 'V8_Bet_Size'] = y_train.iloc[0]
            
    df['V8_Signal'] = ((df['V8_Super_Prob'] >= 0.5) & (df['V8_Bet_Size'] >= 0.5)).astype(int)
    
    df.to_csv('../outputs/SP500_V8_Final.csv', index=False)
    print("V8 Triple Barrier Meta Labeling Complete.")

if __name__ == '__main__':
    run_triple_barrier()
