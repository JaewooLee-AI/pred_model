import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit

def main():
    print("Loading 10YUSB integrated data...")
    df = pd.read_csv('output/10YUSB.csv', index_col='Date', parse_dates=True)
    
    # Forward fill the close yield
    df['10YUSB_Close'] = df['10YUSB_Close'].ffill()
    
    # 1. Target (50-week forward) - yield direction
    # 1 if yield goes up, 0 if yield goes down
    df['Future_Up_50w'] = (df['10YUSB_Close'].shift(-50) > df['10YUSB_Close']).astype(int)
    
    # 2. Ensemble Average (M1980 models as baseline)
    basic_ensemble = ['10YUSB_M1980_F6', '10YUSB_M1980_F12', '10YUSB_M1980_F24']
    df['Ensemble_Avg'] = df[basic_ensemble].mean(axis=1)
    
    # 3. Calculate ROC-AUC
    # We only calculate on history where we have the future target (not NaN in shift)
    # The shift(-50) means the last 50 rows of history won't have a valid target.
    # We also need to exclude the future forecast rows themselves where Close is originally NaN
    
    # We can create a mask where shift(-50) is based on actual known history
    df_history = df[df.index <= '2026-05-01'] # Up to latest known approx date
    valid_mask = df_history['Future_Up_50w'].notna() & df_history['Ensemble_Avg'].notna()
    
    y_true = df_history.loc[valid_mask, 'Future_Up_50w']
    y_pred = df_history.loc[valid_mask, 'Ensemble_Avg']
    
    if len(y_true) > 0:
        roc = roc_auc_score(y_true, y_pred)
        print("=== 10YUSB ROC-AUC Analysis ===")
        print(f"Basic Ensemble_Avg (F6+F12+F24) ROC-AUC for 50-week forward yield: {roc:.4f}")
        if roc < 0.5:
            print(f"Note: Score is < 0.5 ({roc:.4f}), which means the Ensemble score might be inversely correlated with Yield increases (i.e. predicts bond price up / yield down).")
    else:
        print("Not enough historical data for ROC-AUC")
        
    # 4. XGBoost AI Model (for comparison, as requested for S&P500)
    # We'll just run it to see if it improves
    features = ['10YUSB_M1980_F6', '10YUSB_M1980_F12', '10YUSB_M1980_F24',
                '10YUSB_M2000_F6', '10YUSB_M2000_F12', '10YUSB_M2000_F24']
    
    X_train = df_history.loc[valid_mask, features]
    y_train = y_true
    
    tscv = TimeSeriesSplit(n_splits=5)
    auc_scores = []
    for train_idx, test_idx in tscv.split(X_train):
        X_tr, X_te = X_train.iloc[train_idx], X_train.iloc[test_idx]
        y_tr, y_te = y_train.iloc[train_idx], y_train.iloc[test_idx]
        m = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, missing=np.nan, random_state=42)
        m.fit(X_tr, y_tr)
        if len(np.unique(y_te)) > 1:
            auc_scores.append(roc_auc_score(y_te, m.predict_proba(X_te)[:, 1]))
            
    if auc_scores:
        print(f"XGB_Fast AI Model (OOF CV) ROC-AUC: {np.mean(auc_scores):.4f}")
        
    # 5. Generate Future Forecast CSV
    print("\nGenerating output/10YUSB_Ensemble_Forecast.csv ...")
    
    # Reload original to find the NaNs (future dates) properly
    orig_df = pd.read_csv('output/10YUSB.csv', index_col='Date', parse_dates=True)
    future_df = orig_df[orig_df['10YUSB_Close'].isna()].copy()
    
    if future_df.empty:
        # If no NaNs because of ffill earlier, we just take dates >= 2026-05-29
        future_df = df[df.index >= '2026-05-29'].copy()
        
    future_df['Ensemble_Avg'] = future_df[basic_ensemble].mean(axis=1)
    
    forecast_out = future_df[['10YUSB_M1980_F6', '10YUSB_M1980_F12', '10YUSB_M1980_F24', 'Ensemble_Avg']]
    forecast_out.to_csv('output/10YUSB_Ensemble_Forecast.csv')
    print("Saved output/10YUSB_Ensemble_Forecast.csv successfully.")
    print(forecast_out.head())

if __name__ == '__main__':
    main()
