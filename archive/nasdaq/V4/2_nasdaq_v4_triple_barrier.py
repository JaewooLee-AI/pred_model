import pandas as pd
import numpy as np

def triple_barrier_labeling(df, price_col='NASDAQ_Close', t_horizon=12, vol_window=20, pt_mult=2.0, sl_mult=2.0):
    """
    Implements the Triple-Barrier Method for target labeling.
    Labels:
      1 : Hits Upper Barrier (Take-Profit) first -> Bull
      0 : Hits Lower Barrier (Stop-Loss) first -> Bear
      2 : Hits Vertical Barrier (Time Limit) -> Sideways
    """
    prices = df[price_col].values
    
    # Calculate weekly volatility (Standard deviation of weekly returns)
    returns = df[price_col].pct_change()
    volatility = returns.rolling(window=vol_window).std().values
    
    n = len(prices)
    labels = np.full(n, np.nan)
    
    for t in range(n):
        # Skip if price or vol is NaN
        if pd.isna(prices[t]) or pd.isna(volatility[t]):
            continue
            
        p_t = prices[t]
        vol_t = volatility[t]
        
        # Define barriers
        upper_barrier = p_t * (1 + vol_t * pt_mult)
        lower_barrier = p_t * (1 - vol_t * sl_mult)
        
        # Scan forward
        end_idx = min(t + t_horizon, n - 1)
        
        hit_label = np.nan
        for i in range(t + 1, end_idx + 1):
            if pd.isna(prices[i]):
                break # Reached the end of known data
                
            p_i = prices[i]
            if p_i >= upper_barrier:
                hit_label = 1
                break
            elif p_i <= lower_barrier:
                hit_label = 0
                break
                
        # If no horizontal barrier was hit
        if pd.isna(hit_label):
            # Did we actually reach the vertical barrier?
            if end_idx == t + t_horizon and not pd.isna(prices[end_idx]):
                hit_label = 2
            else:
                # We hit the end of available data before t_horizon, so it's unresolved
                hit_label = np.nan
                
        labels[t] = hit_label
        
    return labels

def main():
    df = pd.read_csv('outputs/nasdaq_v4_features.csv', index_col='Date', parse_dates=True)
    
    print("Applying Triple-Barrier Method labeling...")
    df['Target_Regime'] = triple_barrier_labeling(
        df, 
        price_col='NASDAQ_Close', 
        t_horizon=12, 
        vol_window=20, 
        pt_mult=2.0, 
        sl_mult=2.0
    )
    
    # Count distribution
    counts = df['Target_Regime'].value_counts(dropna=False)
    print("Label Distribution:")
    print(counts)
    
    # Save
    df.to_csv('outputs/nasdaq_v4_labeled.csv')
    print("Labeled data saved to outputs/nasdaq_v4_labeled.csv")

if __name__ == '__main__':
    main()
