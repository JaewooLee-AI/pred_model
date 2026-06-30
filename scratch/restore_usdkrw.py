import os
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def main():
    base_dir = "/Users/jwlee/project/pred_model"
    raw_path = os.path.join(base_dir, "archive", "v3", "models", "분석용", "USDKRW.csv")
    rebuilt_path = os.path.join(base_dir, "data", "rebuilt", "USDKRW.csv")
    
    if not os.path.exists(raw_path):
        print(f"[ERROR] Raw path not found: {raw_path}")
        return
        
    df_raw = pd.read_csv(raw_path)
    
    # Target columns for Ridge backcasting (original setup)
    m2000_cols = ['USDKRW_M2000_F12', 'USDKRW_M2000_F24']
    m1980_cols = ['USDKRW_M1980_F12', 'USDKRW_M1980_F24']
    
    # 1. Backcast M2000 missing values using M1980
    for target in m2000_cols:
        missing_mask = df_raw[target].isna() & df_raw[m1980_cols].notna().all(axis=1) & df_raw['USDKRW_Close'].notna()
        train_mask = df_raw[target].notna() & df_raw[m1980_cols].notna().all(axis=1) & df_raw['USDKRW_Close'].notna()
        if missing_mask.sum() > 0:
            X_train = df_raw.loc[train_mask, m1980_cols + ['USDKRW_Close']]
            y_train = df_raw.loc[train_mask, target]
            X_missing = df_raw.loc[missing_mask, m1980_cols + ['USDKRW_Close']]
            model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            model.fit(X_train, y_train)
            df_raw.loc[missing_mask, target] = np.clip(model.predict(X_missing), 0, 100)

    # 2. Backcast USDKRW_Close missing values using Ridge(alpha=1.0) matching the original setup
    close_missing_mask = df_raw['USDKRW_Close'].isna()
    close_train_mask = df_raw['USDKRW_Close'].notna()
    
    feature_cols = ['USDKRW_M1980_F24', 'USDKRW_M1980_F12', 'USDKRW_M2000_F24', 'USDKRW_M2000_F12']
    
    X_train = df_raw.loc[close_train_mask, feature_cols]
    y_train = df_raw.loc[close_train_mask, 'USDKRW_Close']
    X_missing = df_raw.loc[close_missing_mask, feature_cols]
    
    close_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    close_model.fit(X_train, y_train)
    df_raw.loc[close_missing_mask, 'USDKRW_Close'] = close_model.predict(X_missing)
    
    # Save back to data/rebuilt/USDKRW.csv
    df_raw.to_csv(rebuilt_path, index=False)
    print(f"[RESTORE SUCCESS] Successfully restored {rebuilt_path} to original Ridge-imputed baseline!")

if __name__ == "__main__":
    main()
