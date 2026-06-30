import pandas as pd
import numpy as np

def analyze(filename, sig_col):
    df = pd.read_csv(filename)
    df = df.dropna(subset=[sig_col]).copy()
    if len(df) == 0:
        return "No data"
    df['Weekly_Return'] = df['NASDAQ_Close'].pct_change()
    df['Strategy_Return'] = df['Weekly_Return'] * df[sig_col].shift(1)
    df = df.dropna(subset=['Strategy_Return'])
    
    bnh_cum = (1 + df['Weekly_Return']).cumprod()
    strat_cum = (1 + df['Strategy_Return']).cumprod()
    
    bnh_mdd = (bnh_cum / bnh_cum.cummax() - 1).min() * 100
    strat_mdd = (strat_cum / strat_cum.cummax() - 1).min() * 100
    
    bnh_ret = (bnh_cum.iloc[-1] - 1) * 100
    strat_ret = (strat_cum.iloc[-1] - 1) * 100
    
    return f"BnH: Ret {bnh_ret:.2f}%, MDD {bnh_mdd:.2f}% | Strat: Ret {strat_ret:.2f}%, MDD {strat_mdd:.2f}%"

print("V2 Init (Track A):", analyze('outputs/NASDAQ_V2_Initial_Ensemble.csv', 'Meta_Signal'))
print("V2 Adv  (Track A+B):", analyze('outputs/NASDAQ_V2_Advanced_Ensemble.csv', 'Advanced_Signal'))
print("V2 Super (Fallback):", analyze('outputs/NASDAQ_V2_Final_Export.csv', 'Super_Signal'))

df_super = pd.read_csv('outputs/NASDAQ_V2_Final_Export.csv')
print("\nSuper_Signal distribution:")
print(df_super['Super_Signal'].value_counts(dropna=False))

print("\nFallback Triggers:")
print("Tail Risk (Downside Vol > 2.0):", (df_super['Downside_Vol_Z'] > 2.0).sum())
print("Hyper Rally (>0.4 & Z<1.0):", ((df_super['HMM_HyperRally_Prob'] > 0.4) & (df_super['Downside_Vol_Z'] < 1.0)).sum())
