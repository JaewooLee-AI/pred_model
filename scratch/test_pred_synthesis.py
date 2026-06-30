import os
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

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
    df = pd.read_csv('SP500/V16_Strict_OOS/outputs/sp500_v16_backcasted.csv', index_col='Date', parse_dates=True)
    
    # Load SP500_PRED.csv
    pred_df = pd.read_csv('SP500/SP500_PRED.csv')
    pred_df['Date'] = pd.to_datetime(pred_df['Date'].astype(str).str.replace('.', '-'))
    pred_df = pred_df.rename(columns={'Close': 'External_PRED'})
    
    # Align Date to closest Friday
    pred_df['Date'] = align_to_friday(pred_df['Date'])
    pred_df = pred_df.groupby('Date')['External_PRED'].mean().reset_index()
    pred_df = pred_df.set_index('Date')
    
    # Merge
    df = df.join(pred_df, how='left')
    
    print("Overlap count (non-null External_PRED & non-null Close):", df['External_PRED'].notna().sum())
    
    # Backcast External_PRED to 1995
    df['External_PRED'] = backcast_feature(df, 'External_PRED', ['SP500_Close'])
    
    # Calculate Slope and Accel
    df['PRED_Slope'] = df['External_PRED'].diff(4) # 4-week diff
    df['PRED_Accel'] = df['PRED_Slope'].diff(4)   # 4-week accel
    
    print("Data summary after alignment & backcasting:")
    print(df[['SP500_Close', 'External_PRED', 'PRED_Slope', 'PRED_Accel']].describe())
    
if __name__ == '__main__':
    main()
