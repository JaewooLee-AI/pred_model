import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def get_triple_barrier_labels(df, price_col, t_barrier=4, pt_sl=[0.75, 0.75], min_ret=0.015):
    """
    Triple-Barrier Method
    t_barrier: maximum holding period (e.g. 4 weeks)
    pt_sl: [profit_taking_multiplier, stop_loss_multiplier]
    """
    labels = pd.Series(1, index=df.index) # Default to 1 (SIDEWAYS)
    
    # Precompute rolling volatility
    returns = df[price_col].pct_change().fillna(0)
    roll_vol = returns.rolling(window=20, min_periods=5).std().fillna(min_ret)
    
    for i in range(len(df)):
        if pd.isna(df.loc[i, price_col]):
            continue
            
        p0 = df.loc[i, price_col]
        vol = max(roll_vol.iloc[i], min_ret)
        
        up_barrier = p0 * (1 + pt_sl[0] * vol)
        down_barrier = p0 * (1 - pt_sl[1] * vol)
        
        # Check future path
        end_idx = min(i + t_barrier, len(df))
        path = df.loc[i+1:end_idx, price_col]
        
        hit_up = path[path >= up_barrier].index.min()
        hit_down = path[path <= down_barrier].index.min()
        
        if pd.isna(hit_up) and pd.isna(hit_down):
            labels.loc[i] = 1 # Time limit hit, sideways (Class 1)
        elif pd.notna(hit_up) and pd.isna(hit_down):
            labels.loc[i] = 2 # Hit take profit first (Class 2: UP)
        elif pd.isna(hit_up) and pd.notna(hit_down):
            labels.loc[i] = 0 # Hit stop loss first (Class 0: DOWN)
        else:
            # Hit both, see which was hit first
            if hit_up < hit_down:
                labels.loc[i] = 2
            elif hit_down < hit_up:
                labels.loc[i] = 0
            else:
                labels.loc[i] = 1
                
    return labels

def build_regime_labels():
    print("10YUSB Regime Labeling...")
    try:
        df = pd.read_csv('outputs/10YUSB_Enriched.csv')
    except Exception as e:
        print(f"Error loading enriched data: {e}")
        return

    df['Date'] = pd.to_datetime(df['Date'])
    
    # 1. Triple-Barrier Labeling
    print("Computing Triple-Barrier Labels (Multi-class: 2=UP, 1=SIDEWAYS, 0=DOWN)...")
    # V3: We only label the historical data (before 2026) to prevent target leakage
    hist_mask = df['Date'].dt.year < 2026
    
    df['Target_Signal'] = np.nan
    
    labels = get_triple_barrier_labels(
        df[hist_mask].reset_index(drop=True), 
        price_col='10YUSB_Close', 
        t_barrier=4,
        pt_sl=[0.75, 0.75],
        min_ret=0.015
    )
    
    df.loc[hist_mask, 'Target_Signal'] = labels.values
    
    output_path = 'outputs/10YUSB_Labeled.csv'
    df.to_csv(output_path, index=False)
    print(f"Labeling complete. Saved to {output_path}")
    print("\nTriple-Barrier Label Distribution:")
    print(df['Target_Signal'].value_counts())

if __name__ == "__main__":
    build_regime_labels()
