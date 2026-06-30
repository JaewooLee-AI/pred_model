import os
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

def main():
    base_dir = "/Users/jwlee/project/pred_model"
    rebuilt_path = os.path.join(base_dir, "data", "rebuilt", "SP500.csv")
    
    # Load and clean rebuilt data
    df = pd.read_csv(rebuilt_path, index_col='Date', parse_dates=True).sort_index()
    
    # We only analyze the period where we have actual close price data (ends at 2026-06-18)
    hist_df = df[df['SP500_Close'].notna()].copy()
    
    # Calculate actual future returns (4-week, 12-week, and 50-week forward returns)
    hist_df['Return_4w'] = hist_df['SP500_Close'].pct_change(4)
    hist_df['Return_12w'] = hist_df['SP500_Close'].pct_change(12)
    hist_df['Return_50w'] = hist_df['SP500_Close'].pct_change(50)
    
    hist_df['Future_Return_4w'] = hist_df['SP500_Close'].shift(-4) / hist_df['SP500_Close'] - 1
    hist_df['Future_Return_12w'] = hist_df['SP500_Close'].shift(-12) / hist_df['SP500_Close'] - 1
    hist_df['Future_Return_50w'] = hist_df['SP500_Close'].shift(-50) / hist_df['SP500_Close'] - 1
    
    # Define binary labels for future returns (1 if positive, 0 otherwise)
    hist_df['Future_Up_4w'] = (hist_df['Future_Return_4w'] > 0).astype(int)
    hist_df['Future_Up_12w'] = (hist_df['Future_Return_12w'] > 0).astype(int)
    hist_df['Future_Up_50w'] = (hist_df['Future_Return_50w'] > 0).astype(int)
    
    # Add computed spreads
    hist_df['Spread_M1980_F24_F12'] = hist_df['SP500_M1980_F24'] - hist_df['SP500_M1980_F12']
    hist_df['Spread_M2000_F24_F12'] = hist_df['SP500_M2000_F24'] - hist_df['SP500_M2000_F12']
    hist_df['Spread_Consensus_F12'] = hist_df['SP500_M2000_F12'] - hist_df['SP500_M1980_F12']
    hist_df['Spread_Consensus_F24'] = hist_df['SP500_M2000_F24'] - hist_df['SP500_M1980_F24']
    
    # 1. Feature-to-Feature Correlation (to check for Multicollinearity)
    feature_cols = [
        'SP500_M1980_F12', 'SP500_M1980_F24',
        'SP500_M2000_F12', 'SP500_M2000_F24',
        'Spread_M1980_F24_F12', 'Spread_M2000_F24_F12',
        'Spread_Consensus_F12', 'Spread_Consensus_F24'
    ]
    
    corr_matrix = hist_df[feature_cols].corr()
    print("==========================================================================")
    print("                 LSTM FEATURES CORRELATION MATRIX")
    print("==========================================================================")
    print(corr_matrix.round(4).to_string())
    print("\n")
    
    # 2. Linear Correlation with Future Returns
    return_cols = ['Future_Return_4w', 'Future_Return_12w', 'Future_Return_50w']
    corr_with_returns = hist_df[feature_cols + return_cols].corr().loc[feature_cols, return_cols]
    print("==========================================================================")
    print("             PEARSON CORRELATION WITH FUTURE RETURNS")
    print("==========================================================================")
    print(corr_with_returns.round(4).to_string())
    print("\n")
    
    # 3. ROC-AUC for Binary Directional Predictions
    print("==========================================================================")
    print("             ROC-AUC SCORES FOR DIRECTIONAL PREDICTIONS")
    print("==========================================================================")
    
    targets = ['Future_Up_4w', 'Future_Up_12w', 'Future_Up_50w']
    auc_results = []
    
    for feat in feature_cols:
        row = {'Feature': feat}
        for target in targets:
            # Drop NaN rows for this specific calculation
            clean_df = hist_df[[feat, target]].dropna()
            if len(clean_df) > 0 and len(clean_df[target].unique()) > 1:
                auc = roc_auc_score(clean_df[target], clean_df[feat])
                # If AUC is less than 0.5, we show both original and inverted (since inverted can be a signal)
                row[target] = f"{auc:.4f}"
            else:
                row[target] = "N/A"
        auc_results.append(row)
        
    auc_df = pd.DataFrame(auc_results)
    print(auc_df.to_string(index=False))
    print("\n")
    
    # 4. Check descriptive statistics of features
    print("==========================================================================")
    print("                   DESCRIPTIVE STATISTICS OF FEATURES")
    print("==========================================================================")
    print(hist_df[feature_cols].describe().round(2).to_string())

if __name__ == '__main__':
    main()
