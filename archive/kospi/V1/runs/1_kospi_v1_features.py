import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def get_weights_ffd(d, size, thres=1e-5):
    w = [1.]
    for k in range(1, size):
        w_ = -w[-1] / k * (d - k + 1)
        if abs(w_) < thres:
            break
        w.append(w_)
    w = np.array(w[::-1]).reshape(-1, 1)
    return w

def frac_diff_ffd(series, d, thres=1e-2):
    w = get_weights_ffd(d, len(series), thres)
    width = len(w) - 1
    df = pd.Series(index=series.index, dtype=float)
    
    # Require strictly monotonic index
    for i in range(width, len(series)):
        val = np.dot(w.T, series.iloc[i-width:i+1])[0]
        df.iloc[i] = val
    return df

def generate_kospi_features():
    print("Loading Initial Predictions and Master Data...")
    df_init = pd.read_csv('../outputs/KOSPI_V1_Initial_Ensemble.csv')
    df_raw = pd.read_csv('../../../V3/models/KOSPI.csv')
    
    df_init['Date'] = pd.to_datetime(df_init['Date'])
    df_raw['Date'] = pd.to_datetime(df_raw['Date'])
    
    # Merge M2000 features
    m2000_cols = [c for c in df_raw.columns if 'M2000' in c]
    df = pd.merge(df_init, df_raw[['Date'] + m2000_cols], on='Date', how='left')
    df = df.sort_values('Date').reset_index(drop=True)
    
    print("Applying Fractional Differentiation (d=0.25)...")
    d_val = 0.25
    continuous_features = [c for c in df.columns if ('M1980' in c or 'M2000' in c) and 'VOL' not in c]
    
    for col in continuous_features:
        # Fill NA temporarily for Fractional Diff, but restore NA later for M2000
        is_na = df[col].isna()
        series = df[col].ffill().fillna(0)
        frac_col = f'{col}_Frac'
        df[frac_col] = frac_diff_ffd(series, d=d_val)
        df.loc[is_na, frac_col] = np.nan
        
    print("Calculating KOSPI Microstructure Features...")
    
    # 1. Term Structure Spread
    if 'KOSPI_M1980_F6_Frac' in df.columns and 'KOSPI_M1980_F24_Frac' in df.columns:
        df['Spread_Term_Structure'] = df['KOSPI_M1980_F6_Frac'] - df['KOSPI_M1980_F24_Frac']
        
    # 2. Cross-Model Disagreement
    if 'KOSPI_M2000_F12_Frac' in df.columns and 'KOSPI_M1980_F12_Frac' in df.columns:
        df['Spread_Cross_Model'] = df['KOSPI_M2000_F12_Frac'] - df['KOSPI_M1980_F12_Frac']
        
    # 3. Volatility Acceleration Lag
    vol_col = 'KOSPI_M1980_VOL4_F6'
    if vol_col in df_raw.columns:
        df[vol_col] = df_raw[vol_col]
        windows = [3, 5, 10]
        for w in windows:
            # Z-Score
            roll_mean = df[vol_col].rolling(w).mean()
            roll_std = df[vol_col].rolling(w).std().fillna(1e-5)
            df[f'Vol_Z_Score_{w}'] = (df[vol_col] - roll_mean) / roll_std
            
            # Skewness
            df[f'Vol_Skew_{w}'] = df[vol_col].rolling(w).skew().fillna(0)
            
    # Remove early rows that are completely empty due to Frac Diff window
    df = df.dropna(subset=['KOSPI_M1980_F12_Frac'])
    
    out_path = '../outputs/KOSPI_V1_Features.csv'
    df.to_csv(out_path, index=False)
    print(f"Saved V1 Features to {out_path}, Total shape: {df.shape}")

if __name__ == '__main__':
    generate_kospi_features()
