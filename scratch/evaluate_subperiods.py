import pandas as pd
from sklearn.metrics import roc_auc_score

# Load consolidated data
df = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)

# Create Future_50w target
df['Future_Up_50w'] = (df['SP500_Close'].shift(-50) > df['SP500_Close']).astype(int)

# Drop rows where target is NaN (last 50 weeks) or F6 score is missing
df_clean = df.dropna(subset=['SP500_M1980_F6', 'Future_Up_50w']).copy()

# Define sub-periods
periods = [
    ('Full Period', df_clean.index.min(), df_clean.index.max()),
    ('Early Period (1995-2007)', '1995-01-01', '2007-12-31'),
    ('Middle Period (2008-2017)', '2008-01-01', '2017-12-31'),
    ('Recent Period (2018-2026)', '2018-01-01', '2026-05-26')
]

print("M1980_F6 Future_50w Prediction ROC-AUC by Sub-Period:")
print("-" * 75)
for name, start, end in periods:
    sub_df = df_clean.loc[start:end]
    n = len(sub_df)
    if n > 0:
        y_true = sub_df['Future_Up_50w']
        y_score = sub_df['SP500_M1980_F6'] / 100.0
        
        # Calculate base rate
        base_rate = y_true.mean()
        
        try:
            auc = roc_auc_score(y_true, y_score)
            print(f"{name:<28} | N={n:<4} | Base Rate: {base_rate:.2%} | ROC-AUC: {auc:.4f}")
        except ValueError:
            print(f"{name:<28} | N={n:<4} | Base Rate: {base_rate:.2%} | ROC-AUC: N/A (single class)")
            
print("-" * 75)
print("\nComparing F6, F12, F24 for M1980 on Recent Period (2018-2026):")
recent_df = df_clean.loc['2018-01-01':'2026-05-26']
for feat in ['SP500_M1980_F6', 'SP500_M1980_F12', 'SP500_M1980_F24']:
    y_true = recent_df['Future_Up_50w']
    y_score = recent_df[feat] / 100.0
    auc = roc_auc_score(y_true, y_score)
    print(f"{feat:<20} ROC-AUC: {auc:.4f}")
