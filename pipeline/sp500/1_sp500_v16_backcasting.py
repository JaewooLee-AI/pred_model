import os
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Dynamic BASE_DIR
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def backcast_feature(df, target_col, features):
    """
    Train a Ridge regression model on the overlapping period where target_col is not null.
    Then, predict (backcast) the missing values in target_col for the earlier period.
    """
    # Overlapping period (Train data)
    train_mask = df[target_col].notna() & df[features].notna().all(axis=1)
    
    # Missing period (To predict)
    missing_mask = df[target_col].isna() & df[features].notna().all(axis=1)
    
    if missing_mask.sum() == 0:
        return df[target_col] # No missing data to backcast
        
    X_train = df.loc[train_mask, features]
    y_train = df.loc[train_mask, target_col]
    
    X_missing = df.loc[missing_mask, features]
    
    # Build and train mapping model
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    model.fit(X_train, y_train)
    
    # Predict and fill
    y_pred = model.predict(X_missing)
    
    # Clip predictions to valid ranges (0 to 100 for F-scores)
    y_pred = np.clip(y_pred, 0, 100)
    
    filled_series = df[target_col].copy()
    filled_series.loc[missing_mask] = y_pred
    
    return filled_series

def main():
    # Load raw clean SP500 data
    df = pd.read_csv(os.path.join(BASE_DIR, 'data', 'rebuilt', 'SP500.csv'), index_col='Date', parse_dates=True)
    
    print(f"Original Data Length: {len(df)}")
    
    # Features to use for mapping (M1980 features + Close price)
    base_features = [
        'SP500_M1980_F12', 'SP500_M1980_F24', 
        'SP500_Close'
    ]
    
    # We will backcast these M2000 features
    target_features = ['SP500_M2000_F12', 'SP500_M2000_F24']
    
    # Check missing values before backcasting
    print("Missing values BEFORE backcasting:")
    print(df[target_features].isna().sum())
    
    # Apply backcasting
    for target in target_features:
        if target in df.columns:
            print(f"Backcasting {target}...")
            df[target] = backcast_feature(df, target, base_features)
            
    # Check missing values after backcasting
    print("Missing values AFTER backcasting:")
    print(df[target_features].isna().sum())
    
    # Create output directory
    os.makedirs('outputs', exist_ok=True)
    
    # Save backcasted dataset
    df.to_csv('outputs/sp500_v16_backcasted.csv')
    print("Backcasting complete. Saved to outputs/sp500_v16_backcasted.csv")

if __name__ == '__main__':
    main()
