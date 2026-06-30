import pandas as pd
import numpy as np
import xgboost as xgb
import os

def triple_barrier(df, price_col='NASDAQ_Close', side_col='Primary_Side', pt=0.03, sl=-0.03, t1=10):
    events = []
    
    valid_idx = df[df[price_col].notna()].index
    
    for i in range(len(valid_idx) - t1):
        idx = valid_idx[i]
        side = df.loc[idx, side_col]
        if side == 0: continue
            
        p0 = df.loc[idx, price_col]
        
        upper_barrier = p0 * (1 + pt)
        lower_barrier = p0 * (1 + sl)
        
        target_dates = valid_idx[i+1 : i+t1+1]
        path = df.loc[target_dates, price_col]
        
        hit_upper = path[path >= upper_barrier].index.min()
        hit_lower = path[path <= lower_barrier].index.min()
        
        first_touch = pd.NaT
        out_label = 0
        
        if pd.notna(hit_upper) and pd.notna(hit_lower):
            if hit_upper < hit_lower:
                first_touch = hit_upper
                out_label = 1 if side == 1 else 0
            else:
                first_touch = hit_lower
                out_label = 0 if side == 1 else 1
        elif pd.notna(hit_upper):
            first_touch = hit_upper
            out_label = 1 if side == 1 else 0
        elif pd.notna(hit_lower):
            first_touch = hit_lower
            out_label = 0 if side == 1 else 1
        else:
            first_touch = target_dates[-1]
            p_end = df.loc[first_touch, price_col]
            ret = (p_end - p0) / p0
            if side == 1 and ret > 0: out_label = 1
            elif side == -1 and ret < 0: out_label = 1
            else: out_label = 0
            
        events.append({'Date': idx, 'Meta_Label': out_label})
        
    return pd.DataFrame(events).set_index('Date')

def main():
    df = pd.read_csv('outputs/nasdaq_v15_hybrid_primary.csv', index_col='Date', parse_dates=True)
    
    events_df = triple_barrier(df, pt=0.03, sl=-0.03, t1=10)
    df = df.join(events_df, how='left')
    
    features = [
        'NASDAQ_M1980_F12', 'NASDAQ_M1980_F24', 'Spread_M1980_F12_F6',
        'Vol_Ratio_F6', 'Dist_KAMA', 'Primary_Side', 'NASDAQ_M1980_VOL4_F6', 'NASDAQ_M1980_F6'
    ]
    
    train_mask = df['Meta_Label'].notna() & df[features].notna().all(axis=1)
    X_train = df.loc[train_mask, features]
    y_train = df.loc[train_mask, 'Meta_Label']
    
    meta_model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    meta_model.fit(X_train, y_train)
    
    X_all_filled = df[features].ffill().fillna(0)
    meta_prob = meta_model.predict_proba(X_all_filled)[:, 1]
    
    df['Meta_Probability'] = meta_prob
    df.to_csv('outputs/nasdaq_v15_final.csv')
    print("Meta labeling complete. Saved to outputs/nasdaq_v15_final.csv")

if __name__ == '__main__':
    main()
