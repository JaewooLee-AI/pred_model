import pandas as pd

# Load consolidated data
df = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)

# Drop rows where close price is missing
df_clean = df.dropna(subset=['SP500_Close']).copy()

# Calculate binary targets
df_clean['Up_1w'] = (df_clean['SP500_Close'] > df_clean['SP500_Close'].shift(1)).astype(int)
df_clean['Up_4w'] = (df_clean['SP500_Close'] > df_clean['SP500_Close'].shift(4)).astype(int)
df_clean['Up_12w'] = (df_clean['SP500_Close'] > df_clean['SP500_Close'].shift(12)).astype(int)
df_clean['Up_50w'] = (df_clean['SP500_Close'] > df_clean['SP500_Close'].shift(50)).astype(int)

df_clean['Future_Up_4w'] = (df_clean['SP500_Close'].shift(-4) > df_clean['SP500_Close']).astype(int)
df_clean['Future_Up_50w'] = (df_clean['SP500_Close'].shift(-50) > df_clean['SP500_Close']).astype(int)

print("S&P 500 Historical Base Rates (Prior Probabilities of Rising):")
print("-" * 60)
for col in ['Up_1w', 'Up_4w', 'Up_12w', 'Up_50w', 'Future_Up_4w', 'Future_Up_50w']:
    valid_data = df_clean[col].dropna()
    base_rate = valid_data.mean()
    print(f"{col:<15} | Base Rate: {base_rate:.2%} (Up: {valid_data.sum()}, Total: {len(valid_data)})")

print("-" * 60)
print("Classification Metrics for M1980_F6 at different threshold cutoffs (Future_50w):")
# Let's see how M1980_F6 acts as a binary classifier for Future_50w at different score cutoffs
# Thresholds: 20, 40, 50, 60, 80
eval_df = df_clean.dropna(subset=['SP500_M1980_F6', 'Future_Up_50w'])
total_n = len(eval_df)
print(f"Total evaluation samples: {total_n}")
print(f"{'Threshold':<10} | {'Predicted Up %':<15} | {'True Up % when Pred Up (Precision)':<35} | {'True Up % when Pred Down':<25}")
print("-" * 90)
for th in [10, 20, 30, 40, 50, 60, 70, 80, 90]:
    pred_up = (eval_df['SP500_M1980_F6'] >= th).astype(int)
    pred_up_pct = pred_up.mean()
    
    # Precision (True Positive / Predicted Positive)
    pred_up_idx = eval_df[eval_df['SP500_M1980_F6'] >= th]
    precision = pred_up_idx['Future_Up_50w'].mean() if len(pred_up_idx) > 0 else 0
    
    pred_down_idx = eval_df[eval_df['SP500_M1980_F6'] < th]
    precision_down = pred_down_idx['Future_Up_50w'].mean() if len(pred_down_idx) > 0 else 0
    
    print(f"Score >= {th:<2} | {pred_up_pct:<15.2%} | {precision:<35.2%} | {precision_down:<25.2%}")
