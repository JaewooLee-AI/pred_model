import pandas as pd
import numpy as np
from hmmlearn.hmm import GaussianHMM
import warnings
warnings.filterwarnings('ignore')

def get_weights(d, size):
    w = [1.]
    for k in range(1, size):
        w_ = -w[-1] / k * (d - k + 1)
        w.append(w_)
    w = np.array(w[::-1]).reshape(-1, 1)
    return w

def frac_diff(series, d, thres=0.01):
    w = get_weights(d, len(series))
    w_ = w[np.abs(w) > thres]
    if len(w_) == 0:
        w_ = w[-1:]
    
    res = pd.Series(index=series.index, dtype=float)
    for i in range(len(w_) - 1, len(series)):
        val = np.dot(w_.flatten(), series.iloc[i - len(w_) + 1: i + 1])
        res.iloc[i] = float(val)
    return res

def add_rolling_stats(df, col, windows=[3, 5, 10]):
    for w in windows:
        df[f'{col}_std_{w}'] = df[col].rolling(w).std()
        df[f'{col}_skew_{w}'] = df[col].rolling(w).skew()
        df[f'{col}_roc_{w}'] = df[col].pct_change(w)
    return df

def run_features():
    print("V8 Feature Engineering with Synthetic Proxy Close...")
    
    df = pd.read_csv('../../../V3/models/SP500.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # 1. Synthetic Proxy Close for Future Window
    proxy_mask = df['SP500_Close'].isna() & df['SP500_M1980_F6'].notna()
    valid_closes = df.loc[~proxy_mask, 'SP500_Close']
    
    if not valid_closes.empty and proxy_mask.sum() > 0:
        print("Generating Synthetic Proxy Close for Future Window...")
        last_close = valid_closes.iloc[-1]
        returns = valid_closes.pct_change().fillna(0)
        roll_vol = returns.rolling(20, min_periods=5).std().iloc[-1]
        if pd.isna(roll_vol) or roll_vol == 0:
            roll_vol = 0.015
        
        alpha = 1.0 # Scaling factor
        
        # Determine F6 neutral level (usually 50 for RSI-like, but let's check historical median)
        f6_median = df.loc[~proxy_mask, 'SP500_M1980_F6'].median()
        if pd.isna(f6_median):
            f6_median = 50.0
            
        for i in df[proxy_mask].index:
            f6 = df.loc[i, 'SP500_M1980_F6']
            # Prevent direction from blowing up
            direction = (f6 - f6_median) / f6_median
            direction = np.clip(direction, -1.5, 1.5)
            
            new_close = last_close * (1 + alpha * direction * roll_vol)
            df.loc[i, 'SP500_Close'] = new_close
            last_close = new_close
            
        # VERY IMPORTANT: To fix VOL4_F6 crushing, we MUST also proxy VOL4_F6 if it drops to 0 artificially
        # If VOL4_F6 suddenly drops in the proxy mask, we smooth it using EWMA
        # Actually, let's just forward-fill or EWMA smooth VOL4_F6 if it's missing or zeroed out
        vol_col = 'SP500_M1980_VOL4_F6'
        if vol_col in df.columns:
            median_vol = df.loc[~proxy_mask, vol_col].median()
            for i in df[proxy_mask].index:
                # If it's less than 1/4th of median, it's likely crashed due to missing data in upstream
                if df.loc[i, vol_col] < (median_vol * 0.25):
                    df.loc[i, vol_col] = df.loc[i-1, vol_col] * 0.9 + median_vol * 0.1
    
    # 2. HMM Regime Probability
    print("Training HMM for Regime Detection...")
    df['Weekly_Ret'] = df['SP500_Close'].pct_change().fillna(0)
    # Use log returns and VOL4_F6 for HMM if available
    train_mask = df['SP500_M1980_VOL4_F6'].notna() & df['SP500_Close'].notna()
    X_hmm = df.loc[train_mask, ['Weekly_Ret', 'SP500_M1980_VOL4_F6']].fillna(0).values
    
    if len(X_hmm) > 50:
        hmm = GaussianHMM(n_components=2, covariance_type="full", n_iter=1000, random_state=42)
        hmm.fit(X_hmm)
        probs = hmm.predict_proba(X_hmm)
        
        # Identify Bull regime (lower volatility)
        vols = [np.diag(hmm.covars_[i])[1] for i in range(2)]
        bull_idx = np.argmin(vols)
        
        df['HMM_Bull_Prob'] = np.nan
        df.loc[train_mask, 'HMM_Bull_Prob'] = probs[:, bull_idx]
        df['HMM_Bull_Prob'] = df['HMM_Bull_Prob'].fillna(method='ffill').fillna(0.5)
    
    # 3. KAMA & Initial Targets (Fallback baseline)
    print("Calculating KAMA and Initial Target...")
    n = 10
    fast = 2
    slow = 30
    df['Change'] = df['SP500_Close'].diff(n).abs()
    df['Volatility'] = df['SP500_Close'].diff().abs().rolling(n).sum()
    df['ER'] = df['Change'] / df['Volatility'].replace(0, np.nan)
    sc = (df['ER'] * (2/(fast+1) - 2/(slow+1)) + 2/(slow+1))**2
    
    kama = pd.Series(index=df.index, dtype=float)
    first_valid = df['SP500_Close'].first_valid_index()
    if first_valid is not None:
        kama.loc[first_valid] = df['SP500_Close'].loc[first_valid]
        for i in range(first_valid+1, len(df)):
            prev = kama.iloc[i-1]
            if pd.isna(prev): prev = df['SP500_Close'].iloc[i]
            c_sc = sc.iloc[i]
            if pd.isna(c_sc): c_sc = 0.1
            kama.iloc[i] = prev + c_sc * (df['SP500_Close'].iloc[i] - prev)
    df['KAMA_10'] = kama
    df['Target_KAMA'] = (df['SP500_Close'].shift(-1) > df['KAMA_10']).astype(int)
    
    # 4. Fractional Differentiation
    print("Applying Fractional Differentiation...")
    d_val = 0.5
    cols_to_frac = [c for c in df.columns if ('F6' in c or 'F12' in c or 'F24' in c) and 'Frac' not in c]
    for col in cols_to_frac:
        if df[col].notna().sum() > 50:
            df[f'{col}_Frac'] = frac_diff(df[col].fillna(method='ffill'), d_val)
            df = add_rolling_stats(df, f'{col}_Frac')
            
    # 5. Spreads
    print("Calculating Structural Spreads...")
    if 'SP500_M1980_F6_Frac' in df.columns and 'SP500_M1980_F24_Frac' in df.columns:
        df['Spread_A_F24_F6'] = df['SP500_M1980_F6_Frac'] - df['SP500_M1980_F24_Frac']
    if 'SP500_M1980_F6_Frac' in df.columns and 'SP500_M1980_F12_Frac' in df.columns:
        df['Spread_A_F12_F6'] = df['SP500_M1980_F6_Frac'] - df['SP500_M1980_F12_Frac']
        
    df = df.replace([np.inf, -np.inf], np.nan)
    df.to_csv('../outputs/SP500_V8_Features.csv', index=False)
    print("V8 Feature Engineering Complete.")

if __name__ == '__main__':
    run_features()
