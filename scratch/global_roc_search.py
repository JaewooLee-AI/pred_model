import pandas as pd
from sklearn.metrics import roc_auc_score
import numpy as np

def run_roc(asset):
    filepath = f'output/{asset}.csv'
    try:
        df = pd.read_csv(filepath, index_col='Date', parse_dates=True)
    except:
        return
        
    close_col = f'{asset}_Close' if f'{asset}_Close' in df.columns else 'Close'
    if close_col not in df.columns:
        return
        
    df[close_col] = df[close_col].ffill()
    df['Future_50w'] = (df[close_col].shift(-50) > df[close_col]).astype(int)
    
    features = {}
    f6_1980 = f'{asset}_M1980_F6'
    f12_2000 = f'{asset}_M2000_F12'
    f24_1980 = f'{asset}_M1980_F24'
    f24_2000 = f'{asset}_M2000_F24'
    
    if f6_1980 in df.columns: features['F6'] = df[f6_1980]
    if f12_2000 in df.columns: features['F12'] = df[f12_2000]
    if f24_1980 in df.columns and f24_2000 in df.columns:
        features['TypeA(Long_Trend)'] = df[[f24_1980, f24_2000]].mean(axis=1)
    
    if 'F6' in features and 'F12' in features:
        features['Combo_Long(F6+F12)'] = features['F6'] * 0.8 + features['F12'] * 0.2
        features['Combo_Inverse(F6+F12)'] = (100 - features['F6']) * 0.7 + features['F12'] * 0.3
        
    eval_df = df[df[close_col].notna() & df['Future_50w'].notna()].copy()
    start_date = "2020-01-01" # Recent Crisis Era
    
    sub = eval_df.loc[start_date:]
    if len(sub) < 10: return
    
    print(f"\n--- {asset} (Since 2020) ---")
    res = []
    for f_name, f_data in features.items():
        valid = sub[[close_col, 'Future_50w']].copy()
        valid['score'] = f_data
        valid = valid.dropna()
        if len(valid) < 10: continue
            
        y_true = valid['Future_50w']
        y_score = valid['score'] / 100.0
        auc = roc_auc_score(y_true, y_score)
        inv = False
        if roc_auc_score(y_true, 1 - y_score) > auc:
            auc = roc_auc_score(y_true, 1 - y_score)
            inv = True
        res.append((f_name, auc, inv))
        
    res.sort(key=lambda x: x[1], reverse=True)
    for f, a, i in res:
        note = "(Inverted)" if i else ""
        print(f"  {f:<25}: {a:.4f} {note}")

def main():
    assets = ['SP500', 'KOSPI', 'GOLD', 'USDKRW', 'USDJPY', '10YUSB']
    print("GLOBAL ASSET ROC-AUC ZERO-BASE RESEARCH (2020-2025)")
    for asset in assets:
        run_roc(asset)

if __name__ == '__main__':
    main()
