import pandas as pd
import numpy as np

def compute_kama(price, n=10, fast_n=2, slow_n=30):
    """
    Kaufman's Adaptive Moving Average (KAMA)
    """
    change = abs(price.diff(n))
    volatility = price.diff().abs().rolling(n).sum()
    er = change / volatility
    
    fast_sc = 2 / (fast_n + 1)
    slow_sc = 2 / (slow_n + 1)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
    
    kama = np.zeros_like(price)
    kama[:] = np.nan
    
    # Initialize first KAMA with SMA
    first_valid = price.first_valid_index()
    if first_valid is None: return pd.Series(kama, index=price.index)
    first_idx = price.index.get_loc(first_valid)
    
    if first_idx + n < len(price):
        kama[first_idx + n - 1] = price.iloc[first_idx : first_idx+n].mean()
        
    for i in range(first_idx + n, len(price)):
        if pd.isna(sc.iloc[i]) or pd.isna(kama[i-1]):
            kama[i] = price.iloc[i] if pd.isna(kama[i-1]) else kama[i-1]
        else:
            kama[i] = kama[i-1] + sc.iloc[i] * (price.iloc[i] - kama[i-1])
            
    return pd.Series(kama, index=price.index)

def main():
    df = pd.read_csv('outputs/ndq_v6_backcasted.csv', index_col='Date', parse_dates=True)
    
    # 1. KAMA 
    df['KAMA_10'] = compute_kama(df['NASDAQ_Close'], n=10)
    
    # 2. Term Structure Spreads
    df['Spread_M1980_F12_F6'] = df['NASDAQ_M1980_F12'] - df['NASDAQ_M1980_F6']
    df['Spread_M1980_F24_F12'] = df['NASDAQ_M1980_F24'] - df['NASDAQ_M1980_F12']
    
    df['Spread_M2000_F12_F6'] = df['NASDAQ_M2000_F12'] - df['NASDAQ_M2000_F6']
    df['Spread_M2000_F24_F12'] = df['NASDAQ_M2000_F24'] - df['NASDAQ_M2000_F12']
    
    # 3. Consensus Spread (Model Divergence)
    df['Spread_Consensus_F12'] = df['NASDAQ_M2000_F12'] - df['NASDAQ_M1980_F12']
    
    # 4. Volatility Momentum Ratio
    # Avoid division by zero
    df['Vol_Ratio_F6'] = df['NASDAQ_M1980_VOL4_F6'] / (df['NASDAQ_M1980_F6'] + 1e-5)
    
    # 5. Distance to KAMA (REMOVED FOR V6 PURE F-INDICATOR BASELINE)
    # df['Dist_KAMA'] = (df['NASDAQ_Close'] / df['KAMA_10']) - 1
    
    df.to_csv('outputs/ndq_v6_features.csv')
    print("Feature engineering complete. Saved to outputs/ndq_v6_features.csv")

if __name__ == '__main__':
    main()
