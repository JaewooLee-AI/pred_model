import os
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import xgboost as xgb

def build_hybrid_model(df, features, target_col='SP500_Close'):
    # Separate historical data (training) and future data
    train_mask = df[target_col].notna() & df[features].notna().all(axis=1)
    
    X_train = df.loc[train_mask, features]
    y_train = df.loc[train_mask, target_col]
    
    X_all = df[features]
    
    # 1. Base Trend Model (Ridge)
    print("Training Base Trend (Ridge) Model...")
    base_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    base_model.fit(X_train, y_train)
    
    base_pred_train = base_model.predict(X_train)
    
    # 2. Residuals
    residuals = y_train - base_pred_train
    
    # 3. Non-linear Residual Model (XGBoost)
    print("Training Residual (XGBoost) Model...")
    xgb_model = xgb.XGBRegressor(
        n_estimators=100, 
        max_depth=4, 
        learning_rate=0.05, 
        random_state=42,
        n_jobs=-1
    )
    xgb_model.fit(X_train, residuals)
    
    # 4. Final Prediction on All Data (Historical + Future)
    # Fill NAs in X_all. For Dist_KAMA in the future, we ffill it.
    X_all_filled = X_all.ffill().fillna(0)
    
    base_pred_all = base_model.predict(X_all_filled)
    residual_pred_all = xgb_model.predict(X_all_filled)
    
    final_pred_all = base_pred_all + residual_pred_all
    
    df['V16_Predicted_Close'] = final_pred_all
    
    # 5. Determine Primary Side from Prediction Slope (diff > 0)
    df['Primary_Side'] = np.where(df['V16_Predicted_Close'].diff() > 0, 1, -1)
    
    # Save the models
    import joblib
    os.makedirs('models', exist_ok=True)
    joblib.dump(base_model, 'models/sp500_v16_ridge.pkl')
    xgb_model.save_model('models/sp500_v16_xgboost.json')
    
    return df

def main():
    df = pd.read_csv('outputs/sp500_v16_features.csv', index_col='Date', parse_dates=True)
    
    features = [
        'Time_Index',
        'SP500_M1980_F12', 'SP500_M1980_F24',
        'SP500_M2000_F12', 'SP500_M2000_F24',
        'Spread_M1980_F24_F12', 'Spread_M2000_F24_F12',
        'Spread_Consensus_F12', 'Spread_Consensus_F24',
        'Dist_KAMA'
    ]
    
    df = build_hybrid_model(df, features)
    
    df.to_csv('outputs/sp500_v16_hybrid_primary.csv')
    print("Hybrid primary model complete. Saved to outputs/sp500_v16_hybrid_primary.csv")
    
if __name__ == '__main__':
    main()
