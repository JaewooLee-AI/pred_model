import pandas as pd
import numpy as np
from hmmlearn import hmm
import warnings
warnings.filterwarnings('ignore')

def triple_barrier_labeling(df, price_col='USDKRW_Close', t_horizon=12, vol_window=20, pt_mult=2.0, sl_mult=2.0):
    prices = df[price_col].values
    returns = df[price_col].pct_change()
    volatility = returns.rolling(window=vol_window).std().values
    
    n = len(prices)
    labels = np.full(n, np.nan)
    
    for t in range(n):
        if pd.isna(prices[t]) or pd.isna(volatility[t]):
            continue
            
        p_t = prices[t]
        vol_t = volatility[t]
        
        upper_barrier = p_t * (1 + vol_t * pt_mult)
        lower_barrier = p_t * (1 - vol_t * sl_mult)
        
        end_idx = min(t + t_horizon, n - 1)
        hit_label = np.nan
        
        for i in range(t + 1, end_idx + 1):
            if pd.isna(prices[i]):
                break
                
            p_i = prices[i]
            if p_i >= upper_barrier:
                hit_label = 1
                break
            elif p_i <= lower_barrier:
                hit_label = 0
                break
                
        if pd.isna(hit_label):
            if end_idx == t + t_horizon and not pd.isna(prices[end_idx]):
                hit_label = 2
                
        labels[t] = hit_label
        
    return labels

def train_hmm(df):
    train_df = df.dropna(subset=['USDKRW_Close', 'USDKRW_M1980_VOL4_F6']).copy()
    returns = train_df['USDKRW_Close'].pct_change().fillna(0).values.reshape(-1, 1)
    volatility = train_df['USDKRW_M1980_VOL4_F6'].values.reshape(-1, 1)
    
    X = np.column_stack([returns, volatility])
    
    model = hmm.GaussianHMM(n_components=2, covariance_type="diag", n_iter=1000, random_state=42)
    model.fit(X)
    
    regimes = model.predict(X)
    probs = model.predict_proba(X)
    
    # Identify which regime is high volatility (Liquidity Shock)
    vol_mean_0 = volatility[regimes == 0].mean()
    vol_mean_1 = volatility[regimes == 1].mean()
    
    if vol_mean_0 > vol_mean_1:
        # Regime 0 is high vol, flip it so Regime 1 is always high vol
        regimes = 1 - regimes
        probs = probs[:, ::-1]
        
    train_df['HMM_Regime'] = regimes
    train_df['HMM_Prob_Shock'] = probs[:, 1]
    
    df['HMM_Regime'] = train_df['HMM_Regime']
    df['HMM_Prob_Shock'] = train_df['HMM_Prob_Shock']
    
    # Forward fill for recent missing close data (future period) using last known regime or just use volatility
    # Since future period has VOL4_F6 but NO Close, we can predict HMM using just VOL4_F6? No, model needs 2 dims.
    # So we pad returns with 0 for the future period just to get the HMM probability based on volatility.
    
    future_mask = df['USDKRW_Close'].isna() & df['USDKRW_M1980_VOL4_F6'].notna()
    if future_mask.any():
        future_vol = df.loc[future_mask, 'USDKRW_M1980_VOL4_F6'].values.reshape(-1, 1)
        future_ret = np.zeros_like(future_vol)
        X_future = np.column_stack([future_ret, future_vol])
        
        fut_regimes = model.predict(X_future)
        fut_probs = model.predict_proba(X_future)
        
        if vol_mean_0 > vol_mean_1:
            fut_regimes = 1 - fut_regimes
            fut_probs = fut_probs[:, ::-1]
            
        df.loc[future_mask, 'HMM_Regime'] = fut_regimes
        df.loc[future_mask, 'HMM_Prob_Shock'] = fut_probs[:, 1]
        
    return df

def main():
    df = pd.read_csv('outputs/usdkrw_features.csv', index_col='Date', parse_dates=True)
    
    print("Labeling with Triple Barrier Method...")
    df['Primary_Target'] = triple_barrier_labeling(df)
    
    print("Training Hidden Markov Model for Liquidity Regime Extraction...")
    df = train_hmm(df)
    
    counts = df['Primary_Target'].value_counts(dropna=False)
    print("Label Distribution:")
    print(counts)
    
    df.to_csv('outputs/usdkrw_labeled.csv')
    print("Labeling & HMM complete. Saved to outputs/usdkrw_labeled.csv")

if __name__ == '__main__':
    main()
