import pandas as pd
import numpy as np

# Load SP500 Output
df = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)
df = df.sort_index()

# Calculate AI Volatility Score
vol_cols = ['SP500_M1980_VOL4_F6', 'SP500_M2000_VOL4_F6']
if not all(c in df.columns for c in vol_cols):
    print("Volatility columns missing.")
    exit()

df['AI_Vol'] = df[vol_cols].mean(axis=1)

# Find periods where AI_Vol is extremely low (e.g., <= 5)
df['Is_Zero'] = df['AI_Vol'] <= 5.0

# Group consecutive zero periods
df['Block'] = (df['Is_Zero'] != df['Is_Zero'].shift(1)).cumsum()

zero_blocks = df[df['Is_Zero']].groupby('Block').agg(
    Start_Date=('AI_Vol', lambda x: x.index.min()),
    End_Date=('AI_Vol', lambda x: x.index.max()),
    Duration_Weeks=('AI_Vol', 'count'),
    Avg_Vol=('AI_Vol', 'mean')
)

zero_blocks = zero_blocks.sort_values('Duration_Weeks', ascending=False)

print("=== History of Long 'Zero' Volatility Periods (<= 5 score) ===")
print(zero_blocks.head(10))

# Also check future specifically
future = df.loc['2026-06-01':]
print("\n=== Future Volatility Distribution (2026-06 ~) ===")
print(future['AI_Vol'].describe())
