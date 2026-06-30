import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

# 1. Load data
df = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)
df['SP500_Close'] = df['SP500_Close'].ffill()

# 2. Define target (50 weeks future up)
df['Future_Up_50w'] = (df['SP500_Close'].shift(-50) > df['SP500_Close']).astype(int)

# 3. Define features
features = ['SP500_M1980_F6', 'SP500_M1980_F12', 'SP500_M1980_F24']

# Drop NaN for evaluation
mask = df[features + ['Future_Up_50w']].dropna().index

# 4. Create Simple Ensemble (Average)
df['Ensemble_Avg'] = df[features].mean(axis=1)

print("=== ROC-AUC on Full Available History ===")
for f in features:
    score = roc_auc_score(df.loc[mask, 'Future_Up_50w'], df.loc[mask, f])
    print(f"{f}: {score:.4f}")

ensemble_score = roc_auc_score(df.loc[mask, 'Future_Up_50w'], df.loc[mask, 'Ensemble_Avg'])
print(f"Ensemble_Avg: {ensemble_score:.4f}")

# 5. Recent period evaluation (2018+)
recent_mask = mask[mask >= '2018-01-01']
print("\n=== ROC-AUC on Recent Period (2018+) ===")
for f in features:
    score = roc_auc_score(df.loc[recent_mask, 'Future_Up_50w'], df.loc[recent_mask, f])
    print(f"{f}: {score:.4f}")

ensemble_score_recent = roc_auc_score(df.loc[recent_mask, 'Future_Up_50w'], df.loc[recent_mask, 'Ensemble_Avg'])
print(f"Ensemble_Avg: {ensemble_score_recent:.4f}")

# 6. Future Prediction (June 2026 - May 2027)
future_mask = (df.index >= '2026-06-01') & (df.index <= '2027-05-31')
future_df = df.loc[future_mask, features + ['Ensemble_Avg']].copy()
print("\n=== Future Ensemble Forecast Monthly Summary (June 2026 - May 2027) ===")
print(future_df.resample('M').mean())

# Save to CSV
future_df.to_csv('output/SP500_Ensemble_Forecast.csv')
print("\nForecast saved to output/SP500_Ensemble_Forecast.csv")

# 7. Plotting the ensemble prediction
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(12, 6.5), dpi=300)
ax.plot(future_df.index, future_df['SP500_M1980_F6'], color='#ff9999', alpha=0.7, label='F6 (Short-term)', linestyle='--')
ax.plot(future_df.index, future_df['SP500_M1980_F12'], color='#99ff99', alpha=0.7, label='F12 (Mid-term)', linestyle='--')
ax.plot(future_df.index, future_df['SP500_M1980_F24'], color='#9999ff', alpha=0.7, label='F24 (Long-term)', linestyle='--')
ax.plot(future_df.index, future_df['Ensemble_Avg'], color='#ffffff', linewidth=3, label='Ensemble (Avg)')

ax.set_title('S&P 500 Ensemble Forecast (F6-F12-F24)\nJune 2026 - May 2027', fontsize=16, fontweight='bold')
ax.set_ylabel('Forecast Score', fontsize=12)
ax.axhline(60, color='yellow', linestyle=':', label='Strong Buy Threshold (60)')
ax.axhline(50, color='gray', linestyle=':', label='Neutral Threshold (50)')
ax.legend(loc='upper right')

fig.savefig('/Users/jwlee/.gemini/antigravity/brain/a66ef35c-9936-4782-8010-ba4b19924680/sp500_ensemble_forecast.png', bbox_inches='tight')
print("Plot saved to artifacts directory")
