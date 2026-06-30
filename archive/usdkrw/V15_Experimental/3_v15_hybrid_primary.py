import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import xgboost as xgb
import os

def build_hybrid_model(df, features, target_col='USDKRW_Close', current_col='USDKRW_Close'):
    train_mask = df[target_col].notna() & df[features].notna().all(axis=1)
    
    X_train = df.loc[train_mask, features]
    y_train = df.loc[train_mask, target_col]
    X_all = df[features]
    
    base_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    base_model.fit(X_train, y_train)
    
    base_pred_train = base_model.predict(X_train)
    residuals = y_train - base_pred_train
    
    xgb_model = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)
    xgb_model.fit(X_train, residuals)
    
    X_all_filled = X_all.ffill().fillna(0)
    
    base_pred_all = base_model.predict(X_all_filled)
    residual_pred_all = xgb_model.predict(X_all_filled)
    final_pred_all = base_pred_all + residual_pred_all
    
    df['V15_Predicted_Close'] = final_pred_all
    df['Primary_Side'] = np.where(df['V15_Predicted_Close'].diff() > 0, 1, -1)
    
    return df

def main():
    df = pd.read_csv('outputs/usdkrw_v15_features.csv', index_col='Date', parse_dates=True)
    
    features = [
        'Time_Index',
        'USDKRW_M1980_F12', 'USDKRW_M1980_F24',
        'USDKRW_M2000_F12', 'USDKRW_M2000_F24',
        'USDKRW_M1980_F6', 'USDKRW_M2000_F6',
        'Spread_M1980_F24_F12', 'Spread_M2000_F24_F12',
        'Spread_Consensus_F12', 'Dist_KAMA'
    ]
    
    df = build_hybrid_model(df, features)
    df.to_csv('outputs/usdkrw_v15_hybrid_primary.csv')
    print("Hybrid primary model complete. Saved to outputs/usdkrw_v15_hybrid_primary.csv")

if __name__ == '__main__':
    main()
