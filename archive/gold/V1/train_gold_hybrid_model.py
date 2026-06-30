import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings('ignore')

def train_hybrid_pipeline(df, feature_cols, start_year=1995, name="Model"):
    print(f"--- Training {name} (from {start_year}) ---")
    
    # Filter data by start year
    df_train = df[(df['Date'].dt.year >= start_year) & (df['GOLD_Close'].notna())].copy()
    df_test = df[df['Date'].dt.year >= 2026].copy() # Future prediction
    
    # 1. Linear Trend Extrapolation
    # We use a time index to capture the macro upward trend
    df_train['Time_Idx'] = np.arange(len(df_train))
    X_time = df_train[['Time_Idx']]
    y_price = df_train['GOLD_Close']
    
    lin_model = LinearRegression()
    lin_model.fit(X_time, y_price)
    
    # Predict trend and compute residuals
    df_train['Linear_Trend'] = lin_model.predict(X_time)
    df_train['Residual'] = df_train['GOLD_Close'] - df_train['Linear_Trend']
    
    # 2. XGBoost Residual Prediction
    # Fix Temporal Data Leakage: Shift features by 1 to learn X(t-1) -> Y(t)
    X_train = df_train[feature_cols].shift(1).fillna(0)
    y_res = df_train['Residual']
    std_res = np.std(y_res) # For clipping later
    
    xgb_model = xgb.XGBRegressor(
        n_estimators=200, 
        max_depth=4, 
        learning_rate=0.05, 
        random_state=42
    )
    xgb_model.fit(X_train, y_res)
    
    # 3. XGBoost Classification (Triple-Barrier)
    y_cls = df_train['Triple_Barrier_Signal']
    xgb_cls = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        random_state=42
    )
    # Map labels: -1,0,1 -> 0,1,2 for XGBClassifier
    y_cls_mapped = y_cls + 1
    xgb_cls.fit(X_train, y_cls_mapped)
    
    # Predict Future Iteratively (Autoregressive)
    future_start_idx = len(df_train)
    df_test['Time_Idx'] = np.arange(future_start_idx, future_start_idx + len(df_test))
    
    # We need historical prices to compute rolling features
    # Let's keep a list of prices: historical + predicted
    historical_prices = df_train['GOLD_Close'].tolist()
    
    future_prices = []
    future_bull_probs = []
    
    for i in range(len(df_test)):
        # Current time index
        t_idx = df_test['Time_Idx'].iloc[i]
        
        # 1. Predict Linear Trend
        trend_pred = lin_model.predict(pd.DataFrame({'Time_Idx': [t_idx]}))[0]
        
        # 2. Compute dynamic features based on historical_prices
        # We need to recreate the feature row for this step
        current_row = df_test.iloc[i].copy()
        
        # Helper to get the last N prices
        def get_last_n(n):
            return np.array(historical_prices[-n:]) if len(historical_prices) >= n else np.array(historical_prices)
            
        # DD_Velocity
        for w in [10, 20, 50]:
            if f'DD_Velocity_{w}' in feature_cols:
                past_w = get_last_n(w)
                if len(past_w) > 0:
                    roll_max = past_w.max()
                    current_p = past_w[-1] # The last known price
                    dd = (current_p - roll_max) / roll_max if roll_max > 0 else 0
                    days_since_max = len(past_w) - past_w.argmax() - 1
                    vel = dd / days_since_max if days_since_max > 0 else 0
                    current_row[f'DD_Velocity_{w}'] = vel
                    
        # Price Acceleration
        if 'Price_Velocity' in feature_cols or 'Price_Acceleration' in feature_cols:
            past_3 = get_last_n(3)
            if len(past_3) >= 2:
                vel1 = (past_3[-1] - past_3[-2]) / past_3[-2]
                current_row['Price_Velocity'] = vel1
            if len(past_3) >= 3:
                vel2 = (past_3[-2] - past_3[-3]) / past_3[-3]
                accel = vel1 - vel2
                current_row['Price_Acceleration'] = accel
                
        # Distance from Extrema
        for w in [10, 20, 50]:
            if f'Dist_From_Max_{w}' in feature_cols:
                past_w = get_last_n(w)
                if len(past_w) > 0:
                    roll_max = past_w.max()
                    roll_min = past_w.min()
                    current_p = past_w[-1]
                    current_row[f'Dist_From_Max_{w}'] = (current_p - roll_max) / roll_max if roll_max > 0 else 0
                    current_row[f'Dist_From_Min_{w}'] = (current_p - roll_min) / roll_min if roll_min > 0 else 0

        # Construct feature vector
        # Make sure to fillna(0) for any remaining NaNs (e.g. M1980/M2000 features which should be present)
        x_vec = pd.DataFrame([current_row[feature_cols]]).fillna(0)
        
        # 3. Predict Residual
        res_pred = xgb_model.predict(x_vec)[0]
        res_pred = np.clip(res_pred, -2 * std_res, 2 * std_res) # V2: Residual Clipping
        
        # 4. Recombine
        pred_price = trend_pred + res_pred
        
        # V2: EMA Smoothing
        if len(historical_prices) > 0:
            smoothed_price = 0.3 * pred_price + 0.7 * historical_prices[-1]
        else:
            smoothed_price = pred_price
            
        future_prices.append(pred_price)
        historical_prices.append(smoothed_price) # Feedback loop!
        
        # 5. Predict Signal
        prob = xgb_cls.predict_proba(x_vec)[0, 2] # Index 2 is Bull (+1)
        future_bull_probs.append(prob)
        
    df_test[f'{name}_Price_Pred'] = future_prices
    df_test[f'{name}_Bull_Prob'] = future_bull_probs
    
    # Save training fit for visualization
    df_train[f'{name}_Price_Fit'] = df_train['Linear_Trend'] + xgb_model.predict(X_train)
    
    return df_train, df_test

def main():
    print("GOLD Dual-Pipeline Hybrid Learning...")
    df = pd.read_csv('outputs/GOLD_Labeled.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Basic M1980 features
    m1980_cols = [c for c in df.columns if 'M1980' in c and c not in ['Date', 'GOLD_Close']]
    
    # Advanced features we built
    adv_cols = ['DD_Velocity_10', 'DD_Velocity_20', 'DD_Velocity_50', 
                'Price_Velocity', 'Price_Acceleration',
                'Dist_From_Max_20', 'Dist_From_Min_20', 
                'Regime_0_Prob', 'Regime_1_Prob', 'Regime_2_Prob']
    
    # M2000 features
    m2000_cols = [c for c in df.columns if 'M2000' in c and c not in ['Date', 'GOLD_Close']]
    
    # Feature sets
    features_model_A = list(set(m1980_cols + adv_cols))
    features_model_B = list(set(m1980_cols + m2000_cols + adv_cols))
    
    # Train Model A (1995~, M1980 only)
    train_A, test_A = train_hybrid_pipeline(df, features_model_A, start_year=1995, name="Model_A")
    
    # Train Model B (2008~, M1980 + M2000)
    train_B, test_B = train_hybrid_pipeline(df, features_model_B, start_year=2008, name="Model_B")
    
    # Merge Results for Future
    final_test = pd.merge(test_A[['Date', 'Model_A_Price_Pred', 'Model_A_Bull_Prob']], 
                          test_B[['Date', 'Model_B_Price_Pred', 'Model_B_Bull_Prob']], 
                          on='Date', how='inner')
    
    # Ensemble Blending (Soft Routing / Averaging)
    # V2: Dynamic Decay Weighting for Model B
    decay_factors = 0.5 * (0.95 ** np.arange(len(final_test)))
    
    final_test['Ensemble_Price_Pred'] = (
        (1 - decay_factors) * final_test['Model_A_Price_Pred'] + 
        decay_factors * final_test['Model_B_Price_Pred']
    )
    final_test['Ensemble_Bull_Prob'] = (
        (1 - decay_factors) * final_test['Model_A_Bull_Prob'] + 
        decay_factors * final_test['Model_B_Bull_Prob']
    )
    
    final_test.to_csv('outputs/GOLD_Future_Predictions.csv', index=False)
    print("Dual Pipeline Predictions Saved to outputs/GOLD_Future_Predictions.csv")
    
    # Also save the fitted curves for plotting
    train_A.to_csv('outputs/GOLD_Model_A_Fit.csv', index=False)
    train_B.to_csv('outputs/GOLD_Model_B_Fit.csv', index=False)
    
if __name__ == "__main__":
    main()
