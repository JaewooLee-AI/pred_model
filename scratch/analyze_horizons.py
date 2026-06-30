import os
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

def main():
    base_dir = "/Users/jwlee/project/pred_model"
    rebuilt_path = os.path.join(base_dir, "data", "rebuilt", "SP500.csv")
    
    # Load rebuilt data
    df = pd.read_csv(rebuilt_path, index_col='Date', parse_dates=True).sort_index()
    
    # Analyze the historical period where we have actual close price data (up to 2026-06-18)
    hist_df = df[df['SP500_Close'].notna()].copy()
    
    # Calculate actual future returns for 6w and 24w
    hist_df['Future_Return_6w'] = hist_df['SP500_Close'].shift(-6) / hist_df['SP500_Close'] - 1
    hist_df['Future_Return_12w'] = hist_df['SP500_Close'].shift(-12) / hist_df['SP500_Close'] - 1
    hist_df['Future_Return_24w'] = hist_df['SP500_Close'].shift(-24) / hist_df['SP500_Close'] - 1
    
    hist_df['Future_Up_6w'] = (hist_df['Future_Return_6w'] > 0).astype(int)
    hist_df['Future_Up_12w'] = (hist_df['Future_Return_12w'] > 0).astype(int)
    hist_df['Future_Up_24w'] = (hist_df['Future_Return_24w'] > 0).astype(int)
    
    # Define features
    f_1980_12 = 'SP500_M1980_F12'
    f_1980_24 = 'SP500_M1980_F24'
    f_2000_12 = 'SP500_M2000_F12'
    f_2000_24 = 'SP500_M2000_F24'
    
    # Calculate spreads
    hist_df['Spread_M1980_24_12'] = hist_df[f_1980_24] - hist_df[f_1980_12]
    hist_df['Spread_M2000_24_12'] = hist_df[f_2000_24] - hist_df[f_2000_12]
    hist_df['Spread_Cons_F12'] = hist_df[f_2000_12] - hist_df[f_1980_12]
    hist_df['Spread_Cons_F24'] = hist_df[f_2000_24] - hist_df[f_1980_24]
    hist_df['Spread_Cross_A'] = hist_df[f_2000_24] - hist_df[f_1980_12]
    hist_df['Spread_Cross_B'] = hist_df[f_2000_12] - hist_df[f_1980_24]
    
    eval_cols = [
        f_1980_12, f_1980_24, f_2000_12, f_2000_24,
        'Spread_M1980_24_12', 'Spread_M2000_24_12',
        'Spread_Cons_F12', 'Spread_Cons_F24',
        'Spread_Cross_A', 'Spread_Cross_B'
    ]
    
    horizons = ['Future_Up_6w', 'Future_Up_12w', 'Future_Up_24w']
    results = []
    
    for feat in eval_cols:
        row = {'Feature / Spread': feat}
        for target in horizons:
            clean_df = hist_df[[feat, target]].dropna()
            if len(clean_df) > 0 and len(clean_df[target].unique()) > 1:
                auc = roc_auc_score(clean_df[target], clean_df[feat])
                row[target] = auc
            else:
                row[target] = np.nan
        results.append(row)
        
    res_df = pd.DataFrame(results)
    
    print("==========================================================================")
    print("      예측 목표 구간별 역사적 ROC-AUC 비교 (6주 vs 12주 vs 24주)")
    print("==========================================================================")
    
    # Format table for output
    formatted_df = res_df.copy()
    for col in horizons:
        formatted_df[col] = formatted_df[col].map(lambda x: f"{x:.4f}" if not pd.isna(x) else "N/A")
        
    print(formatted_df.to_string(index=False))

if __name__ == '__main__':
    main()
