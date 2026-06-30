import pandas as pd
import numpy as np

def triple_barrier_labeling(df, price_col='NASDAQ_Close', t_horizon=12, vol_window=20, pt_mult=2.0, sl_mult=2.0):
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

def main():
    df = pd.read_csv('outputs/nasdaq_v14_features.csv', index_col='Date', parse_dates=True)
    
    df['Primary_Target'] = triple_barrier_labeling(
        df, 
        price_col='NASDAQ_Close', 
        t_horizon=12, 
        vol_window=20, 
        pt_mult=2.0, 
        sl_mult=2.0
    )
    
    counts = df['Primary_Target'].value_counts(dropna=False)
    print("Label Distribution:")
    print(counts)
    
    df.to_csv('outputs/nasdaq_v14_labeled.csv')
    print("Labeled data saved to outputs/nasdaq_v14_labeled.csv")

if __name__ == '__main__':
    main()
