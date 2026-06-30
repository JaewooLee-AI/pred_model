import os
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

# Dynamic BASE_DIR
BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))

def compute_kama(price, n=10, fast_n=2, slow_n=30):
    change = abs(price.diff(n))
    volatility = price.diff().abs().rolling(n).sum()
    er = change / (volatility + 1e-8)
    
    fast_sc = 2 / (fast_n + 1)
    slow_sc = 2 / (slow_n + 1)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
    
    kama = np.zeros_like(price)
    kama[:] = np.nan
    
    first_valid = price.first_valid_index()
    if first_valid is None: 
        return pd.Series(kama, index=price.index)
    first_idx = price.index.get_loc(first_valid)
    
    if first_idx + n < len(price):
        kama[first_idx + n - 1] = price.iloc[first_idx : first_idx+n].mean()
        
    for i in range(first_idx + n, len(price)):
        if pd.isna(sc.iloc[i]) or pd.isna(kama[i-1]):
            kama[i] = price.iloc[i] if pd.isna(kama[i-1]) else kama[i-1]
        else:
            kama[i] = kama[i-1] + sc.iloc[i] * (price.iloc[i] - kama[i-1])
            
    return pd.Series(kama, index=price.index)

def align_to_friday(date_series):
    diff = date_series.dt.weekday - 4
    diff = np.where(diff > 3, diff - 7, diff)
    diff = np.where(diff < -3, diff + 7, diff)
    return date_series - pd.to_timedelta(diff, unit='D')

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
    filled_series = df[target_col].copy()
    filled_series.loc[missing_mask] = y_pred
    
    return filled_series

def main():
    # Load backcasted baseline data from SP500 V16
    df = pd.read_csv(os.path.join(BASE_DIR, 'pipeline/sp500/outputs/sp500_v16_backcasted.csv'), index_col='Date', parse_dates=True)
    
    # Load SP500_PRED.csv
    pred_df = pd.read_csv(os.path.join(BASE_DIR, 'data/rebuilt/SP500_PRED.csv'))
    pred_df['Date'] = pd.to_datetime(pred_df['Date'].astype(str).str.replace('.', '-'))
    pred_df = pred_df.rename(columns={'Close': 'External_PRED'})
    
    # Align and group daily predictions to weekly Friday
    pred_df['Date'] = align_to_friday(pred_df['Date'])
    pred_df = pred_df.groupby('Date')['External_PRED'].mean().reset_index()
    pred_df = pred_df.set_index('Date')
    
    # Merge External_PRED with our dataset
    df = df.join(pred_df, how='left')
    
    # Backcast External_PRED prior to 2020 using S&P500 Close price
    df['External_PRED'] = backcast_feature(df, 'External_PRED', ['SP500_Close'])
    
    # Compute slope and acceleration of the External_PRED cycle
    df['PRED_Slope'] = df['External_PRED'].diff(4) # 4-week diff
    df['PRED_Accel'] = df['PRED_Slope'].diff(4)   # 4-week acceleration
    
    # 1. KAMA 
    df['KAMA_10'] = compute_kama(df['SP500_Close'], n=10)
    
    # 2. Term Structure Spreads (F24 - F12)
    df['Spread_M1980_F24_F12'] = df['SP500_M1980_F24'] - df['SP500_M1980_F12']
    df['Spread_M2000_F24_F12'] = df['SP500_M2000_F24'] - df['SP500_M2000_F12']
    
    # 3. Consensus Spread (Model Divergence)
    df['Spread_Consensus_F12'] = df['SP500_M2000_F12'] - df['SP500_M1980_F12']
    df['Spread_Consensus_F24'] = df['SP500_M2000_F24'] - df['SP500_M1980_F24']
    
    # 4. Rolling Price Volatility (20-week rolling std of returns)
    returns = df['SP500_Close'].pct_change()
    df['Rolling_Vol_20'] = returns.rolling(window=20).std()
    
    # 5. Distance to KAMA
    df['Dist_KAMA'] = (df['SP500_Close'] / df['KAMA_10']) - 1
    
    # 6. Time Index for Linear Trend Extrapolation
    df['Time_Index'] = np.arange(len(df))
    
    # Create output directory
    os.makedirs('outputs', exist_ok=True)
    
    # Save the dataset
    df.to_csv('outputs/sp500_v17_features.csv')
    print("V17 Feature engineering complete. Saved to outputs/sp500_v17_features.csv")

if __name__ == '__main__':
    main()
