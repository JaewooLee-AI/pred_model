import pandas as pd
from sklearn.metrics import roc_auc_score
import numpy as np

def main():
    df = pd.read_csv('output/NASDAQ.csv', index_col='Date', parse_dates=True)
    if 'NASDAQ_Close' in df.columns:
        df['NASDAQ_Close'] = df['NASDAQ_Close'].ffill()
        
    df['Future_50w'] = (df['NASDAQ_Close'].shift(-50) > df['NASDAQ_Close']).astype(int)
    
    # Base Features
    df['Base_M1980_F6'] = df['NASDAQ_M1980_F6']
    df['Base_M2000_F12'] = df['NASDAQ_M2000_F12']
    df['Base_M1980_F24'] = df['NASDAQ_M1980_F24']
    
    # Types
    df['TypeA_Trend'] = df[['NASDAQ_M1980_F24', 'NASDAQ_M2000_F24']].mean(axis=1)
    df['TypeB_Hybrid'] = df['NASDAQ_M2000_F12'] * 0.5 + df['NASDAQ_M1980_F6'] * 0.5
    df['TypeC_Reversion'] = df['NASDAQ_M1980_F12'] * 0.5 + (100 - df['NASDAQ_M1980_F6']) * 0.5
    
    # New Combinations
    df['Combo_1'] = df['NASDAQ_M1980_F6'] * 0.8 + df['NASDAQ_M2000_F12'] * 0.2
    df['Combo_2'] = df['TypeA_Trend'] * 0.5 + df['NASDAQ_M1980_F6'] * 0.5
    
    eval_df = df[df['NASDAQ_Close'].notna() & df['Future_50w'].notna()].copy()
    
    features = ['Base_M1980_F6', 'Base_M2000_F12', 'Base_M1980_F24', 'TypeA_Trend', 'TypeB_Hybrid', 'TypeC_Reversion', 'Combo_1', 'Combo_2']
    
    periods = [
        ("Full 30-Year Era", eval_df.index.min(), eval_df.index.max()),
        ("Recent Crisis Era (2020-2025)", "2020-01-01", eval_df.index.max())
    ]
    
    for name, start, end in periods:
        sub = eval_df.loc[start:end]
        if len(sub) < 10: continue
        print(f"--- {name} ---")
        res = []
        for feat in features:
            valid = sub[[feat, 'Future_50w']].dropna()
            y_true = valid['Future_50w']
            y_score = valid[feat] / 100.0
            auc = roc_auc_score(y_true, y_score)
            inv = False
            if roc_auc_score(y_true, 1 - y_score) > auc:
                auc = roc_auc_score(y_true, 1 - y_score)
                inv = True
            res.append((feat, auc, inv))
            
        res.sort(key=lambda x: x[1], reverse=True)
        for f, a, i in res:
            note = "(Inv)" if i else ""
            print(f"{f:<20}: {a:.4f} {note}")
        print()
        
if __name__ == '__main__':
    main()
