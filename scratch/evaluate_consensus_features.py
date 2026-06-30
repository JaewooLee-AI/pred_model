import os
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

def win_rate(x):
    return (x > 0).mean() * 100.0 if len(x) > 0 else 0

def main():
    base_dir = "/Users/jwlee/project/pred_model"
    rebuilt_path = os.path.join(base_dir, "data", "rebuilt", "SP500.csv")
    
    # Load and clean rebuilt data
    df = pd.read_csv(rebuilt_path, index_col='Date', parse_dates=True).sort_index()
    
    # Only analyze the historical period with actual closes
    hist_df = df[df['SP500_Close'].notna()].copy()
    
    # Target calculations
    hist_df['Future_Return_4w'] = hist_df['SP500_Close'].shift(-4) / hist_df['SP500_Close'] - 1
    hist_df['Future_Return_12w'] = hist_df['SP500_Close'].shift(-12) / hist_df['SP500_Close'] - 1
    hist_df['Future_Return_50w'] = hist_df['SP500_Close'].shift(-50) / hist_df['SP500_Close'] - 1
    
    hist_df['Future_Up_4w'] = (hist_df['Future_Return_4w'] > 0).astype(int)
    hist_df['Future_Up_12w'] = (hist_df['Future_Return_12w'] > 0).astype(int)
    hist_df['Future_Up_50w'] = (hist_df['Future_Return_50w'] > 0).astype(int)
    
    # ------------------ FEATURE ENGINEERING ------------------
    # 1. Consensus (Average of M1980 and M2000)
    hist_df['Consensus_F12'] = (hist_df['SP500_M1980_F12'] + hist_df['SP500_M2000_F12']) / 2.0
    hist_df['Consensus_F24'] = (hist_df['SP500_M1980_F24'] + hist_df['SP500_M2000_F24']) / 2.0
    
    # 2. Consensus Spread (F24 - F12 of Consensus)
    hist_df['Spread_Consensus_24_12'] = hist_df['Consensus_F24'] - hist_df['Consensus_F12']
    
    # 3. Consensus Velocity (4-week momentum of consensus)
    hist_df['Velocity_Consensus_F12'] = hist_df['Consensus_F12'] - hist_df['Consensus_F12'].shift(4)
    hist_df['Velocity_Consensus_F24'] = hist_df['Consensus_F24'] - hist_df['Consensus_F24'].shift(4)
    
    # 4. Strict Agreement Indicators (Bullish and Bearish)
    # High score means both models predict high upward probability
    hist_df['Bull_Agreement_F12'] = np.minimum(hist_df['SP500_M1980_F12'], hist_df['SP500_M2000_F12'])
    # Low score means both models predict low upward probability (highly bearish agreement)
    # To make it positively correlated with returns, we define Bear_Agreement as the maximum of both (so if both are low, this is low)
    hist_df['Bear_Agreement_F12'] = np.maximum(hist_df['SP500_M1980_F12'], hist_df['SP500_M2000_F12'])
    
    # Let's test these new features
    new_features = [
        'Consensus_F12', 'Consensus_F24',
        'Spread_Consensus_24_12',
        'Velocity_Consensus_F12', 'Velocity_Consensus_F24',
        'Bull_Agreement_F12', 'Bear_Agreement_F12'
    ]
    
    # Correlation matrix with future returns
    return_cols = ['Future_Return_4w', 'Future_Return_12w', 'Future_Return_50w']
    corr_table = hist_df[new_features + return_cols].corr().loc[new_features, return_cols]
    
    print("==========================================================================")
    print("             PEARSON CORRELATION OF NEW CONSENSUS FEATURES")
    print("==========================================================================")
    print(corr_table.round(4).to_string())
    print("\n")
    
    # ROC-AUC table
    print("==========================================================================")
    print("             ROC-AUC SCORES OF NEW CONSENSUS FEATURES")
    print("==========================================================================")
    
    targets = ['Future_Up_4w', 'Future_Up_12w', 'Future_Up_50w']
    auc_results = []
    
    for feat in new_features:
        row = {'Feature': feat}
        for target in targets:
            clean_df = hist_df[[feat, target]].dropna()
            if len(clean_df) > 0 and len(clean_df[target].unique()) > 1:
                auc = roc_auc_score(clean_df[target], clean_df[feat])
                row[target] = f"{auc:.4f}"
            else:
                row[target] = "N/A"
        auc_results.append(row)
        
    auc_df = pd.DataFrame(auc_results)
    print(auc_df.to_string(index=False))
    print("\n")
    
    # Check the future values of these new features to see if they capture the crash
    print("==========================================================================")
    print("      NEW CONSENSUS FEATURES IN THE FORECAST PERIOD (OCT - DEC 2026)")
    print("==========================================================================")
    
    # Compute on the full dataset
    df['Consensus_F12'] = (df['SP500_M1980_F12'] + df['SP500_M2000_F12']) / 2.0
    df['Consensus_F24'] = (df['SP500_M1980_F24'] + df['SP500_M2000_F24']) / 2.0
    df['Spread_Consensus_24_12'] = df['Consensus_F24'] - df['Consensus_F12']
    df['Velocity_Consensus_F12'] = df['Consensus_F12'] - df['Consensus_F12'].shift(4)
    df['Bull_Agreement_F12'] = np.minimum(df['SP500_M1980_F12'], df['SP500_M2000_F12'])
    
    show_cols = ['SP500_M1980_F12', 'SP500_M2000_F12', 'Consensus_F12', 'Spread_Consensus_24_12', 'Velocity_Consensus_F12', 'Bull_Agreement_F12']
    print(df.loc['2026-10-09':'2026-12-25', show_cols].to_string())

if __name__ == '__main__':
    main()
