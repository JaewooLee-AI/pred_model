import pandas as pd
import numpy as np
from sklearn.mixture import GaussianMixture
import warnings
warnings.filterwarnings('ignore')

def get_triple_barrier_labels(df, price_col, vol_col=None, t_barrier=4, pt_sl=[1.5, 1.0], min_ret=0.015):
    """
    Triple-Barrier Method
    t_barrier: maximum holding period (e.g. 4 weeks)
    pt_sl: [profit_taking_multiplier, stop_loss_multiplier]
    """
    labels = pd.Series(0, index=df.index)
    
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
            labels.loc[i] = 0 # Time limit hit, sideways
        elif pd.notna(hit_up) and pd.isna(hit_down):
            labels.loc[i] = 1 # Hit take profit first
        elif pd.isna(hit_up) and pd.notna(hit_down):
            labels.loc[i] = -1 # Hit stop loss first
        else:
            # Hit both, see which was hit first
            if hit_up < hit_down:
                labels.loc[i] = 1
            elif hit_down < hit_up:
                labels.loc[i] = -1
            else:
                labels.loc[i] = 0
                
    return labels

def build_regime_labels():
    print("GOLD Regime Labeling...")
    try:
        df = pd.read_csv('outputs/GOLD_Enriched.csv')
    except Exception as e:
        print(f"Error loading enriched data: {e}")
        return

    df['Date'] = pd.to_datetime(df['Date'])
    
    # 1. Triple-Barrier Labeling
    print("Computing Triple-Barrier Labels...")
    df['Triple_Barrier_Signal'] = get_triple_barrier_labels(
        df, 
        price_col='GOLD_Close', 
        vol_col=None,
        t_barrier=4,
        pt_sl=[1.5, 1.5],
        min_ret=0.015
    )
    
    # 2. HMM / GMM Regime Detection
    # Using GaussianMixture as a robust alternative for finding Regimes
    print("Computing Regimes (GMM approximation of HMM)...")
    df['Returns'] = df['GOLD_Close'].pct_change().fillna(0)
    
    # We use Returns and Volatility for Regime clustering
    # Fill NA for clustering
    cluster_data = df[['Returns', 'GOLD_M1980_VOL4_F6']].fillna(0)
    
    gmm = GaussianMixture(n_components=3, covariance_type='full', random_state=42)
    gmm.fit(cluster_data)
    
    # Predict probabilities for each regime
    probs = gmm.predict_proba(cluster_data)
    
    # Determine the semantic meaning of each regime based on returns and vol
    means = gmm.means_
    # means[:, 0] = returns, means[:, 1] = volatility
    # We want:
    # Regime 0: High Return, Low Vol (Up-trend)
    # Regime 1: Low Return, High Vol (Down-trend)
    # Regime 2: Mixed / Extreme Vol (Event-driven V-shape)
    
    df['Regime_0_Prob'] = probs[:, 0]
    df['Regime_1_Prob'] = probs[:, 1]
    df['Regime_2_Prob'] = probs[:, 2]
    
    output_path = 'outputs/GOLD_Labeled.csv'
    df.to_csv(output_path, index=False)
    print(f"Labeling complete. Saved to {output_path}")
    
    print("\nTriple-Barrier Label Distribution:")
    print(df['Triple_Barrier_Signal'].value_counts())

if __name__ == "__main__":
    build_regime_labels()
