import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def get_weights_ffd(d, thres=1e-4):
    w, k = [1.], 1
    while True:
        w_ = -w[-1] / k * (d - k + 1)
        if abs(w_) < thres:
            break
        w.append(w_)
        k += 1
    return np.array(w[::-1])

def frac_diff_ffd(series, d, thres=1e-4):
    w = get_weights_ffd(d, thres)
    width = len(w) - 1
    df = pd.Series(index=series.index, dtype=float)
    
    for i in range(width, len(series)):
        window = series.iloc[i-width:i+1].values
        if pd.isna(window).any():
            continue
        val = np.dot(w, window)
        df.iloc[i] = val
    return df

def calculate_kama(series, n=10, fast=2, slow=20):
    change = abs(series.diff(n))
    volatility = abs(series.diff()).rolling(n).sum()
    er = change / volatility
    
    fast_c = 2 / (fast + 1)
    slow_c = 2 / (slow + 1)
    
    sc = (er * (fast_c - slow_c) + slow_c) ** 2
    
    kama = pd.Series(index=series.index, dtype=float)
    first_valid = series.first_valid_index()
    if first_valid is None: return kama
    
    kama.loc[first_valid + n - 1] = series.loc[first_valid:first_valid + n - 1].mean()
    
    for i in range(first_valid + n, len(series)):
        prev_kama = kama.iloc[i-1]
        kama.iloc[i] = prev_kama + sc.iloc[i] * (series.iloc[i] - prev_kama)
        
    return kama

def generate_v5_features():
    print("Loading V3 Master Data for NASDAQ...")
    df = pd.read_csv('../../../V3/models/NASDAQ.csv')
    df['Date'] = pd.to_datetime(df['Date'].astype(str).str.replace('.', '-'))
    
    print("Loading 10YUSB data...")
    df_10y = pd.read_csv('../../../V3/models/10YUSB.csv')
    df_10y['Date'] = pd.to_datetime(df_10y['Date'].astype(str).str.replace('.', '-'))
    
    # Merge
    df = pd.merge(df, df_10y[['Date', '10YUSB_Close']], on='Date', how='left')
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Fill missing 10YUSB with forward fill
    df['10YUSB_Close'] = df['10YUSB_Close'].ffill()
    
    print("Calculating KAMA and dynamic targets (NASDAQ optimized: fast=2, slow=20)...")
    df['KAMA_10'] = calculate_kama(df['NASDAQ_Close'], n=10, fast=2, slow=20)
    df['Target_KAMA'] = (df['NASDAQ_Close'] > df['KAMA_10']).astype(int)
    df.loc[df['NASDAQ_Close'].isna(), 'Target_KAMA'] = np.nan
    
    print("Applying Fractional Differentiation (d=0.5)...")
    d_val = 0.5
    f_features = [
        'NASDAQ_M1980_F6', 'NASDAQ_M1980_F12', 'NASDAQ_M1980_F24',
        'NASDAQ_M2000_F6', 'NASDAQ_M2000_F12', 'NASDAQ_M2000_F24',
        'NASDAQ_M1980_VOL4_F6', '10YUSB_Close'
    ]
    
    frac_features = []
    for col in f_features:
        if col in df.columns:
            frac_col = f"{col}_Frac"
            df[frac_col] = frac_diff_ffd(df[col], d=d_val)
            frac_features.append(frac_col)
            
    print("Calculating Advanced Spread Features...")
    
    if 'NASDAQ_M1980_F24_Frac' in df.columns:
        df['Spread_A_F24_F6'] = df['NASDAQ_M1980_F24_Frac'] - df['NASDAQ_M1980_F6_Frac']
        df['Spread_A_F12_F6'] = df['NASDAQ_M1980_F12_Frac'] - df['NASDAQ_M1980_F6_Frac']
    
    if 'NASDAQ_M2000_F24_Frac' in df.columns:
        df['Spread_B_F24_F6'] = df['NASDAQ_M2000_F24_Frac'] - df['NASDAQ_M2000_F6_Frac']
        df['Spread_B_F12_F6'] = df['NASDAQ_M2000_F12_Frac'] - df['NASDAQ_M2000_F6_Frac']
    
        df['Model_Spread_F6'] = df['NASDAQ_M2000_F6_Frac'] - df['NASDAQ_M1980_F6_Frac']
        df['Model_Spread_F12'] = df['NASDAQ_M2000_F12_Frac'] - df['NASDAQ_M1980_F12_Frac']
        df['Model_Spread_F24'] = df['NASDAQ_M2000_F24_Frac'] - df['NASDAQ_M1980_F24_Frac']
    
    out_cols = ['Date', 'NASDAQ_Close', 'KAMA_10', 'Target_KAMA'] + frac_features + [
        'Spread_A_F24_F6', 'Spread_A_F12_F6',
        'Spread_B_F24_F6', 'Spread_B_F12_F6',
        'Model_Spread_F6', 'Model_Spread_F12', 'Model_Spread_F24'
    ]
    
    out_df = df[[c for c in out_cols if c in df.columns]].copy()
    out_df.to_csv('../outputs/NASDAQ_V5_Features.csv', index=False)
    print(f"Saved V5-NDQ Features to ../outputs/NASDAQ_V5_Features.csv, Total shape: {out_df.shape}")

if __name__ == '__main__':
    generate_v5_features()
