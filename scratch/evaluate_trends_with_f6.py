import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

# 1. Load consolidated SP500 file
df = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)

# 2. Forward fill close prices
df['SP500_Close'] = df['SP500_Close'].ffill()

# 3. Create targets
df['Target_1w'] = (df['SP500_Close'] > df['SP500_Close'].shift(1)).astype(int)
df['Target_4w'] = (df['SP500_Close'] > df['SP500_Close'].shift(4)).astype(int)
df['Target_8w'] = (df['SP500_Close'] > df['SP500_Close'].shift(8)).astype(int)
df['Target_12w'] = (df['SP500_Close'] > df['SP500_Close'].shift(12)).astype(int)
df['Target_50w'] = (df['SP500_Close'] > df['SP500_Close'].shift(50)).astype(int)
df['Future_4w'] = (df['SP500_Close'].shift(-4) > df['SP500_Close']).astype(int)
df['Future_50w'] = (df['SP500_Close'].shift(-50) > df['SP500_Close']).astype(int)

# Overlap period (where we have all models: M1980 and M2000 F6, F12, F24)
# Note that we only evaluate on rows where we have close price and targets (which excludes the final 50 weeks for Future_50w, etc.)
# So we drop rows where Target_50w/Future_50w might be NaN or models are NaN.
overlap_df = df.dropna(subset=['SP500_Close', 'SP500_M1980_F12', 'SP500_M1980_F24', 'SP500_M1980_F6', 'SP500_M2000_F12', 'SP500_M2000_F24', 'SP500_M2000_F6']).copy()

# Filter out rows where future target is NaN (the last 50 weeks)
eval_df = overlap_df.dropna(subset=['Future_50w']).copy()

features = [
    'SP500_M1980_F6', 'SP500_M1980_F12', 'SP500_M1980_F24',
    'SP500_M2000_F6', 'SP500_M2000_F12', 'SP500_M2000_F24'
]

print(f"Overlap Period for Evaluation: {eval_df.index.min().date()} to {eval_df.index.max().date()} (N={len(eval_df)})")

results = []
for target in ['Target_4w', 'Target_12w', 'Target_50w', 'Future_4w', 'Future_50w']:
    row = {'Target': target}
    for feat in features:
        y_true = eval_df[target]
        y_score = eval_df[feat] / 100.0
        try:
            auc = roc_auc_score(y_true, y_score)
            row[feat] = round(auc, 4)
        except Exception as e:
            row[feat] = np.nan
    results.append(row)

res_df = pd.DataFrame(results)
print("\nROC-AUC Scores of all features (including F6):")
print(res_df.to_string(index=False))

# Let's also check the spread dynamics of M1980 (e.g. F24 - F12, F12 - F6, etc.)
eval_df['Spread_24_12_1980'] = eval_df['SP500_M1980_F24'] - eval_df['SP500_M1980_F12']
eval_df['Spread_12_6_1980'] = eval_df['SP500_M1980_F12'] - eval_df['SP500_M1980_F6']
eval_df['Spread_24_6_1980'] = eval_df['SP500_M1980_F24'] - eval_df['SP500_M1980_F6']

spread_features = ['Spread_24_12_1980', 'Spread_12_6_1980', 'Spread_24_6_1980']
spread_results = []
for target in ['Target_12w', 'Target_50w', 'Future_4w', 'Future_50w']:
    row = {'Target': target}
    for feat in spread_features:
        y_true = eval_df[target]
        y_score = eval_df[feat]
        try:
            auc = roc_auc_score(y_true, y_score)
            row[feat] = round(auc, 4)
        except Exception:
            row[feat] = np.nan
    spread_results.append(row)

spread_df = pd.DataFrame(spread_results)
print("\nROC-AUC Scores of M1980 Spread Combinations:")
print(spread_df.to_string(index=False))
