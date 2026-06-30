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
    
    # Calculate actual future returns
    hist_df['Future_Return_4w'] = hist_df['SP500_Close'].shift(-4) / hist_df['SP500_Close'] - 1
    hist_df['Future_Return_12w'] = hist_df['SP500_Close'].shift(-12) / hist_df['SP500_Close'] - 1
    hist_df['Future_Return_50w'] = hist_df['SP500_Close'].shift(-50) / hist_df['SP500_Close'] - 1
    
    hist_df['Future_Up_4w'] = (hist_df['Future_Return_4w'] > 0).astype(int)
    hist_df['Future_Up_12w'] = (hist_df['Future_Return_12w'] > 0).astype(int)
    hist_df['Future_Up_50w'] = (hist_df['Future_Return_50w'] > 0).astype(int)
    
    # Define the 4 base features
    # M1980_F12, M1980_F24, M2000_F12, M2000_F24
    f_1980_12 = 'SP500_M1980_F12'
    f_1980_24 = 'SP500_M1980_F24'
    f_2000_12 = 'SP500_M2000_F12'
    f_2000_24 = 'SP500_M2000_F24'
    
    # Calculate all 6 spread combinations
    spreads = {
        'Spread_M1980_24_12': hist_df[f_1980_24] - hist_df[f_1980_12],  # 1. 1980 기간 구조 (24 - 12)
        'Spread_M2000_24_12': hist_df[f_2000_24] - hist_df[f_2000_12],  # 2. 2000 기간 구조 (24 - 12)
        'Spread_Cons_F12': hist_df[f_2000_12] - hist_df[f_1980_12],    # 3. F12 모델 일치도 (2000 - 1980)
        'Spread_Cons_F24': hist_df[f_2000_24] - hist_df[f_1980_24],    # 4. F24 모델 일치도 (2000 - 1980)
        'Spread_Cross_A': hist_df[f_2000_24] - hist_df[f_1980_12],     # 5. 크로스 A (2000_F24 - 1980_F12)
        'Spread_Cross_B': hist_df[f_2000_12] - hist_df[f_1980_24]      # 6. 크로스 B (2000_F12 - 1980_F24)
    }
    
    for name, series in spreads.items():
        hist_df[name] = series
        
    spread_cols = list(spreads.keys())
    
    # 1. Pearson Correlation Table
    return_cols = ['Future_Return_4w', 'Future_Return_12w', 'Future_Return_50w']
    corr_table = hist_df[spread_cols + return_cols].corr().loc[spread_cols, return_cols]
    
    print("==========================================================================")
    print("       6가지 스프레드 조합의 역사적 상관관계 (Pearson Correlation)")
    print("==========================================================================")
    print(corr_table.round(4).to_string())
    print("\n")
    
    # 2. ROC-AUC Table
    print("==========================================================================")
    print("       6가지 스프레드 조합의 역사적 상승 확률 예측력 (ROC-AUC)")
    print("==========================================================================")
    
    targets = ['Future_Up_4w', 'Future_Up_12w', 'Future_Up_50w']
    auc_results = []
    
    for feat in spread_cols:
        row = {'Spread Combination': feat}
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
    
    # 3. Descriptive Stats
    print("==========================================================================")
    print("                6가지 스프레드 지표의 기초 통계량")
    print("==========================================================================")
    print(hist_df[spread_cols].describe().round(2).to_string())

if __name__ == '__main__':
    main()
