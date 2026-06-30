import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def get_triple_barrier_labels(df, price_col, t_barrier=4, pt_sl=[0.75, 0.75], min_ret=0.015):
    """
    Triple-Barrier Method
    Returns:
        Series of labels:
        2: UP (Take Profit hit first)
        1: SIDEWAYS (Time Expiration hit first without touching PT/SL)
        0: DOWN (Stop Loss hit first)
    """
    events = []
    for i in range(len(df)):
        if pd.isna(df.loc[i, price_col]):
            events.append(np.nan)
            continue
            
        p0 = df.loc[i, price_col]
        # Avoid zero division
        if p0 == 0:
            events.append(np.nan)
            continue
            
        # Calculate dynamic barrier using recent 20-period volatility if available
        # fallback to min_ret
        if i >= 20:
            ret_20 = df.loc[i-20:i, price_col].pct_change().dropna()
            vol = ret_20.std() if len(ret_20) > 0 else min_ret
        else:
            vol = min_ret
            
        if pd.isna(vol) or vol == 0:
            vol = min_ret
            
        pt = p0 * (1 + pt_sl[0] * vol)
        sl = p0 * (1 - pt_sl[1] * vol)
        
        # Look ahead up to t_barrier
        end_idx = min(i + t_barrier, len(df))
        path = df.loc[i+1:end_idx-1, price_col]
        
        hit_pt = path[path >= pt].index.min()
        hit_sl = path[path <= sl].index.min()
        
        if pd.isna(hit_pt) and pd.isna(hit_sl):
            label = 1 # SIDEWAYS (Time barrier hit)
        elif pd.isna(hit_sl):
            label = 2 # UP
        elif pd.isna(hit_pt):
            label = 0 # DOWN
        elif hit_pt < hit_sl:
            label = 2 # UP
        else:
            label = 0 # DOWN
            
        events.append(label)
    return pd.Series(events)

def build_regime_labels():
    try:
        df = pd.read_csv('outputs/DX_Enriched.csv')
    except Exception as e:
        print(f"Error loading enriched data: {e}")
        return

    df['Date'] = pd.to_datetime(df['Date'])
    
    print("Computing Triple-Barrier Labels (Multi-class: 2=UP, 1=SIDEWAYS, 0=DOWN)...")
    
    # We only label historical data (before 2026) to prevent target leakage
    hist_mask = df['Date'].dt.year < 2026
    
    df['Target_Signal'] = np.nan
    labels = get_triple_barrier_labels(
        df[hist_mask].reset_index(drop=True), 
        price_col='DX_Close', 
        t_barrier=4,
        pt_sl=[0.75, 0.75],
        min_ret=0.015
    )
    df.loc[hist_mask, 'Target_Signal'] = labels.values
    
    output_path = 'outputs/DX_Labeled.csv'
    df.to_csv(output_path, index=False)
    print(f"Labeling complete. Saved to {output_path}")

if __name__ == "__main__":
    build_regime_labels()
