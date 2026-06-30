import os
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Dynamic BASE_DIR
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def backcast_feature(df, target_col, features):
    train_mask = df[target_col].notna() & df[features].notna().all(axis=1)
    missing_mask = df[target_col].isna() & df[features].notna().all(axis=1)
    
    if missing_mask.sum() == 0:
        return df[target_col]
        
    X_train = df.loc[train_mask, features]
    y_train = df.loc[train_mask, target_col]
    X_missing = df.loc[missing_mask, features]
    
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_missing)
    y_pred = np.clip(y_pred, 0, 100)
    
    filled_series = df[target_col].copy()
    filled_series.loc[missing_mask] = y_pred
    
    return filled_series

def main():
    # Load 10YUSB data
    df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'rebuilt', '10YUSB.csv'))
    df['Date'] = pd.to_datetime(df['Date'].astype(str).str.replace('.', '-'))
    df.set_index('Date', inplace=True)
    
    # Set future close prices to NaN (after 2026-05-22) to avoid leakage and enable correct future masking
    df.loc[df.index > '2026-05-22', '10YUSB_Close'] = np.nan
    
    print(f"Original Data Length: {len(df)}")
    
    base_features = [
        '10YUSB_M1980_F12', '10YUSB_M1980_F24', 
        '10YUSB_Close'
    ]
    target_features = ['10YUSB_M2000_F12', '10YUSB_M2000_F24']
    
    print("Missing values BEFORE backcasting:")
    print(df[target_features].isna().sum())
    
    for target in target_features:
        if target in df.columns:
            print(f"Backcasting {target}...")
            df[target] = backcast_feature(df, target, base_features)
            
    print("Missing values AFTER backcasting:")
    print(df[target_features].isna().sum())
    
    os.makedirs('outputs', exist_ok=True)
    df.to_csv('outputs/10yusb_v16_backcasted.csv')
    print("Backcasting complete. Saved to outputs/10yusb_v16_backcasted.csv")

if __name__ == '__main__':
    main()
