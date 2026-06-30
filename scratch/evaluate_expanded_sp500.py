import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
import os

# 1. Load Data
df = pd.read_csv('docs/SP500_M1980_Expanded.csv', index_col=0, parse_dates=True)
df.index.name = 'Date'

# Clean up
df['Close'] = df['Close'].ffill()

# 2. Define Binary Targets
df['Target_4w'] = (df['Close'] > df['Close'].shift(4)).astype(int)
df['Target_12w'] = (df['Close'] > df['Close'].shift(12)).astype(int)
df['Target_50w'] = (df['Close'] > df['Close'].shift(50)).astype(int)
df['Future_4w'] = (df['Close'].shift(-4) > df['Close']).astype(int)
df['Future_50w'] = (df['Close'].shift(-50) > df['Close']).astype(int)

# 3. Overall ROC-AUC Evaluation
# Drop rows where target or features are NaN
eval_df = df.dropna(subset=['Close', 'F6', 'F12', 'F18', 'F24', 'Future_50w']).copy()

print(f"Overall Evaluation Period: {eval_df.index.min().date()} to {eval_df.index.max().date()} (N={len(eval_df)})")

features = ['F6', 'F12', 'F18', 'F24']
results = []
for target in ['Target_4w', 'Target_12w', 'Target_50w', 'Future_4w', 'Future_50w']:
    row = {'Target': target}
    for feat in features:
        y_true = eval_df[target]
        y_score = eval_df[feat] / 100.0
        try:
            auc = roc_auc_score(y_true, y_score)
            row[feat] = round(auc, 4)
        except Exception:
            row[feat] = np.nan
    results.append(row)

res_df = pd.DataFrame(results)
print("\nROC-AUC Scores of S&P500 Expanded (Fast 2.5s Logic) features:")
print(res_df.to_string(index=False))

# 4. Sub-Period ROC-AUC for Future_50w
print("\nSub-Period ROC-AUC for Future_50w (M1980 Expanded):")
print("-" * 65)

periods = [
    ('Full Period', eval_df.index.min(), eval_df.index.max()),
    ('Early Period (1980-2007)', '1980-01-01', '2007-12-31'),
    ('Middle Period (2008-2017)', '2008-01-01', '2017-12-31'),
    ('Recent Period (2018-2026)', '2018-01-01', '2026-05-26')
]

for name, start, end in periods:
    sub_df = eval_df.loc[start:end]
    n = len(sub_df)
    if n > 0:
        print(f"\n--- {name} (N={n}) ---")
        for feat in features:
            y_true = sub_df['Future_50w']
            y_score = sub_df[feat] / 100.0
            try:
                auc = roc_auc_score(y_true, y_score)
                print(f"{feat:<6} | ROC-AUC: {auc:.4f}")
            except Exception:
                print(f"{feat:<6} | ROC-AUC: N/A")

# 5. Future predictions for June 2026 to May 2027
start_date = '2026-06-01'
end_date = '2027-05-31'
future_df = df.loc[start_date:end_date]

print("\nS&P500 Expanded (Fast 2.5s Logic) Future Predictions (June 2026 - May 2027):")
print(future_df[['F6', 'F12', 'F18', 'F24']].to_string())

# 6. Generate Plot
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(12, 6.5), dpi=300)

ax.plot(future_df.index, future_df['F6'], color='#00f2fe', label='F6 (Short-term)', linewidth=2.0, alpha=0.9)
ax.plot(future_df.index, future_df['F12'], color='#b92b27', label='F12 (Medium-term)', linewidth=2.2, alpha=0.9)
ax.plot(future_df.index, future_df['F18'], color='#9b59b6', label='F18 (Intermed-term)', linewidth=2.3, alpha=0.8)
ax.plot(future_df.index, future_df['F24'], color='#ffd200', label='F24 (Long-term)', linewidth=2.5, alpha=0.9)

# We will analyze future_df values in the main thread to add proper shading, but let's apply general shading
ax.axvspan(pd.to_datetime('2026-06-01'), pd.to_datetime('2026-08-31'), color='#2ecc71', alpha=0.1, label='Bullish Zone')
ax.axvspan(pd.to_datetime('2026-09-01'), pd.to_datetime('2026-12-31'), color='#e74c3c', alpha=0.1, label='Bearish Correction')
ax.axvspan(pd.to_datetime('2027-01-01'), pd.to_datetime('2027-05-15'), color='#f1c40f', alpha=0.08, label='Consolidation / Rebound')

ax.set_title('S&P 500 Expanded Future Trend (Fast 2.5s Logic)\nForecast Period: June 2026 - May 2027', fontsize=16, fontweight='bold', color='#ffffff', pad=20)
ax.set_ylabel('Upward Momentum Score (%)', fontsize=12, labelpad=10)
ax.set_xlabel('Prediction Date (E_DATE)', fontsize=12, labelpad=10)
ax.set_ylim(-5, 105)
ax.grid(True, color='#444444', linestyle='--', alpha=0.5)
ax.legend(loc='lower left', framealpha=0.2, facecolor='#222222', edgecolor='#666666', fontsize=10)

for spine in ax.spines.values():
    spine.set_color('#444444')

artifact_dir = '/Users/jwlee/.gemini/antigravity/brain/a66ef35c-9936-4782-8010-ba4b19924680'
os.makedirs(artifact_dir, exist_ok=True)
save_path = os.path.join(artifact_dir, 'sp500_expanded_future_trend.png')

plt.tight_layout()
plt.savefig(save_path, facecolor='#111111', bbox_inches='tight')
print(f"\nExpanded S&P500 Chart saved successfully to {save_path}")
