import pandas as pd
import numpy as np
import warnings
from hmmlearn.hmm import GaussianHMM
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings('ignore')

def compute_rsi(data, window=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def compute_bb_width(data, window=20, num_std=2):
    rolling_mean = data.rolling(window=window).mean()
    rolling_std = data.rolling(window=window).std()
    upper_band = rolling_mean + (rolling_std * num_std)
    lower_band = rolling_mean - (rolling_std * num_std)
    return (upper_band - lower_band) / rolling_mean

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

def calculate_kama(series, n=10, fast=2, slow=30):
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

def add_rolling_features(df, base_cols, windows=[3, 5, 10]):
    new_cols = []
    for col in base_cols:
        for w in windows:
            # Rolling Std
            std_col = f'{col}_std_{w}'
            df[std_col] = df[col].rolling(w).std().fillna(0)
            new_cols.append(std_col)
            
            # Rolling Skewness
            skew_col = f'{col}_skew_{w}'
            df[skew_col] = df[col].rolling(w).skew().fillna(0)
            new_cols.append(skew_col)
            
            # Momentum (Rate of Change)
            roc_col = f'{col}_roc_{w}'
            df[roc_col] = df[col].pct_change(periods=w).replace([np.inf, -np.inf], 0).fillna(0)
            new_cols.append(roc_col)
            
    return df, new_cols

def generate_v9_features():
    print("Loading V3 Master Data for S&P 500...")
    df = pd.read_csv('../../../V3/models/SP500.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    print("Calculating KAMA and dynamic targets...")
    df['KAMA_10'] = calculate_kama(df['SP500_Close'], n=10, fast=2, slow=30)
    df['Target_KAMA'] = (df['SP500_Close'] > df['KAMA_10']).astype(int)
    df.loc[df['SP500_Close'].isna(), 'Target_KAMA'] = np.nan
    
    print("Applying Fractional Differentiation (d=0.5)...")
    d_val = 0.5
    f_features = [
        'SP500_M1980_F6', 'SP500_M1980_F12', 'SP500_M1980_F24',
        'SP500_M2000_F6', 'SP500_M2000_F12', 'SP500_M2000_F24',
        'SP500_M1980_VOL4_F6'
    ]
    
    frac_features = []
    for col in f_features:
        if col in df.columns:
            # Forward-fill any spurious NaNs in the middle of the series
            # so that frac_diff_ffd doesn't invalidate 200 subsequent rows
            df[col] = df[col].ffill()
            frac_col = f"{col}_Frac"
            df[frac_col] = frac_diff_ffd(df[col], d=d_val)
            frac_features.append(frac_col)
            
    print("Calculating Advanced Spread Features...")
    df['Spread_A_F24_F6'] = df['SP500_M1980_F24_Frac'] - df['SP500_M1980_F6_Frac']
    df['Spread_A_F12_F6'] = df['SP500_M1980_F12_Frac'] - df['SP500_M1980_F6_Frac']
    df['Spread_B_F24_F6'] = df['SP500_M2000_F24_Frac'] - df['SP500_M2000_F6_Frac']
    df['Spread_B_F12_F6'] = df['SP500_M2000_F12_Frac'] - df['SP500_M2000_F6_Frac']
    df['Model_Spread_F6'] = df['SP500_M2000_F6_Frac'] - df['SP500_M1980_F6_Frac']
    df['Model_Spread_F12'] = df['SP500_M2000_F12_Frac'] - df['SP500_M1980_F12_Frac']
    df['Model_Spread_F24'] = df['SP500_M2000_F24_Frac'] - df['SP500_M1980_F24_Frac']
    
    print("Calculating NASDAQ V4 Technical Indicators...")
    df['Vol_Delta_4W'] = df['SP500_M1980_VOL4_F6'].diff(4).fillna(0)
    df['DMA_50'] = (df['SP500_Close'] / df['SP500_Close'].rolling(50).mean()) - 1
    df['RSI_14'] = compute_rsi(df['SP500_Close'], 14)
    df['BB_Width_20'] = compute_bb_width(df['SP500_Close'], 20)
    df['DMA_50'] = df['DMA_50'].fillna(0)
    df['RSI_14'] = df['RSI_14'].fillna(50) # Neutral RSI
    df['BB_Width_20'] = df['BB_Width_20'].fillna(0)
    
    print("Calculating Time Series Lag/Rolling Features (PDF 6.2)...")
    base_for_rolling = ['SP500_M1980_F6_Frac', 'SP500_M2000_F6_Frac', 'SP500_M1980_VOL4_F6_Frac']
    df, rolling_cols = add_rolling_features(df, base_for_rolling, windows=[3, 5, 10])
    
    print("Fitting Hidden Markov Model for Latent Regime (PDF 5.3)...")
    df['Weekly_Return'] = df['SP500_Close'].pct_change()
    
    # HMM requires no NaNs. We use return and Volatility Frac
    hmm_df = df[['Date', 'Weekly_Return', 'SP500_M1980_VOL4_F6_Frac']].dropna()
    
    scaler = StandardScaler()
    X_hmm = scaler.fit_transform(hmm_df[['Weekly_Return', 'SP500_M1980_VOL4_F6_Frac']])
    
    hmm = GaussianHMM(n_components=2, covariance_type="diag", n_iter=100, random_state=42)
    hmm.fit(X_hmm)
    hidden_states = hmm.predict_proba(X_hmm)
    
    # Identify which state is the "Bull/Stable" state (higher return, lower vol)
    mean_ret_0 = scaler.inverse_transform([[hmm.means_[0][0], hmm.means_[0][1]]])[0][0]
    mean_ret_1 = scaler.inverse_transform([[hmm.means_[1][0], hmm.means_[1][1]]])[0][0]
    
    bull_state_idx = 0 if mean_ret_0 > mean_ret_1 else 1
    
    hmm_df['HMM_Bull_Prob'] = hidden_states[:, bull_state_idx]
    
    df = pd.merge(df, hmm_df[['Date', 'HMM_Bull_Prob']], on='Date', how='left')
    df['HMM_Bull_Prob'] = df['HMM_Bull_Prob'].bfill().fillna(0.5)
    
    out_cols = ['Date', 'SP500_Close', 'KAMA_10', 'Target_KAMA'] + frac_features + [
        'Spread_A_F24_F6', 'Spread_A_F12_F6',
        'Spread_B_F24_F6', 'Spread_B_F12_F6',
        'Model_Spread_F6', 'Model_Spread_F12', 'Model_Spread_F24',
        'HMM_Bull_Prob',
        'Vol_Delta_4W', 'DMA_50', 'RSI_14', 'BB_Width_20'
    ] + rolling_cols
    
    out_df = df[[c for c in out_cols if c in df.columns]].copy()
    out_df.to_csv('../outputs/SP500_V9_Features.csv', index=False)
    print(f"Saved V9 Advanced Features to ../outputs/SP500_V9_Features.csv, Total shape: {out_df.shape}")

if __name__ == '__main__':
    generate_v9_features()
