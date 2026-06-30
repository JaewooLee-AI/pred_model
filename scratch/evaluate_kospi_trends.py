import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt
import os

# 1. Load and Merge Data
df_1980 = pd.read_csv('docs/KOSPI_M1980.csv', index_col='Date', parse_dates=True)
df_2000 = pd.read_csv('docs/KOSPI_M2000.csv', index_col='Date', parse_dates=True)

# Merge
df = df_1980.join(df_2000.drop(columns=['KOSPI_Close'], errors='ignore'), how='outer')
df = df.sort_index()

# Clean up KOSPI close
df['KOSPI_Close'] = df['KOSPI_Close'].ffill()

# 2. Define Binary Targets
df['Target_4w'] = (df['KOSPI_Close'] > df['KOSPI_Close'].shift(4)).astype(int)
df['Target_12w'] = (df['KOSPI_Close'] > df['KOSPI_Close'].shift(12)).astype(int)
df['Target_50w'] = (df['KOSPI_Close'] > df['KOSPI_Close'].shift(50)).astype(int)
df['Future_4w'] = (df['KOSPI_Close'].shift(-4) > df['KOSPI_Close']).astype(int)
df['Future_50w'] = (df['KOSPI_Close'].shift(-50) > df['KOSPI_Close']).astype(int)

# 3. Overall ROC-AUC Evaluation (Overlap period: where both M1980 and M2000 are present)
overlap_df = df.dropna(subset=['KOSPI_Close', 'KOSPI_M1980_F12', 'KOSPI_M1980_F24', 'KOSPI_M2000_F12', 'KOSPI_M2000_F24']).copy()
eval_df = overlap_df.dropna(subset=['Future_50w']).copy()

print(f"Overall Evaluation Period: {eval_df.index.min().date()} to {eval_df.index.max().date()} (N={len(eval_df)})")

features = ['KOSPI_M1980_F12', 'KOSPI_M1980_F24', 'KOSPI_M2000_F12', 'KOSPI_M2000_F24']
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
print("\nROC-AUC Scores of KOSPI features predicting trends:")
print(res_df.to_string(index=False))

# 4. Sub-Period ROC-AUC for M1980 predicting Future_50w
print("\nSub-Period ROC-AUC for KOSPI M1980 Future_50w:")
print("-" * 65)
# We do not have F6 in this file yet
print("Available columns:", df.columns.tolist())

df_m1980_clean = df.dropna(subset=['KOSPI_M1980_F12', 'Future_50w']).copy()
periods = [
    ('Full Period', df_m1980_clean.index.min(), df_m1980_clean.index.max()),
    ('Early Period (1995-2007)', '1995-01-01', '2007-12-31'),
    ('Middle Period (2008-2017)', '2008-01-01', '2017-12-31'),
    ('Recent Period (2018-2026)', '2018-01-01', '2026-05-26')
]

for name, start, end in periods:
    sub_df = df_m1980_clean.loc[start:end]
    n = len(sub_df)
    if n > 0:
        y_true = sub_df['Future_50w']
        for feat in ['KOSPI_M1980_F12', 'KOSPI_M1980_F24']:
            y_score = sub_df[feat] / 100.0
            auc = roc_auc_score(y_true, y_score)
            print(f"{name:<28} | N={n:<4} | {feat:<18} | ROC-AUC: {auc:.4f}")

# 5. Future predictions for June 2026 to May 2027
start_date = '2026-06-01'
end_date = '2027-05-31'
future_df = df.loc[start_date:end_date]

print("\nKOSPI Future Predictions (June 2026 - May 2027):")
print(future_df[['KOSPI_M1980_F12', 'KOSPI_M1980_F24', 'KOSPI_M2000_F12', 'KOSPI_M2000_F24']].to_string())

# 6. Generate Plot
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(12, 6.5), dpi=300)

ax.plot(future_df.index, future_df['KOSPI_M1980_F12'], color='#b92b27', label='F12 (Medium-term)', linewidth=2.2, alpha=0.9)
ax.plot(future_df.index, future_df['KOSPI_M1980_F24'], color='#ffd200', label='F24 (Long-term)', linewidth=2.5, alpha=0.9)

# Highlights / Background shading for KOSPI phases
# Let's inspect values to define phases later in the python script or do basic shading
ax.axvspan(pd.to_datetime('2026-06-01'), pd.to_datetime('2026-08-15'), color='#2ecc71', alpha=0.1, label='1. Bullish Rally')
ax.axvspan(pd.to_datetime('2026-08-15'), pd.to_datetime('2026-12-31'), color='#e74c3c', alpha=0.1, label='2. Severe Decline')
ax.axvspan(pd.to_datetime('2027-01-01'), pd.to_datetime('2027-03-15'), color='#f1c40f', alpha=0.08, label='3. Volatile Floor / Rebound')
ax.axvspan(pd.to_datetime('2027-03-15'), pd.to_datetime('2027-05-15'), color='#00f2fe', alpha=0.12, label='4. Strong Bullish Expansion')

ax.set_title('KOSPI Trend Prediction (M1980 Model)\nForecast Period: June 2026 - May 2027', fontsize=16, fontweight='bold', color='#ffffff', pad=20)
ax.set_ylabel('Upward Momentum Score (%)', fontsize=12, labelpad=10)
ax.set_xlabel('Prediction Date (E_DATE)', fontsize=12, labelpad=10)
ax.set_ylim(-5, 105)
ax.grid(True, color='#444444', linestyle='--', alpha=0.5)
ax.legend(loc='lower left', framealpha=0.2, facecolor='#222222', edgecolor='#666666', fontsize=10)

for spine in ax.spines.values():
    spine.set_color('#444444')

artifact_dir = '/Users/jwlee/.gemini/antigravity/brain/a66ef35c-9936-4782-8010-ba4b19924680'
os.makedirs(artifact_dir, exist_ok=True)
save_path = os.path.join(artifact_dir, 'kospi_future_trend.png')

plt.tight_layout()
plt.savefig(save_path, facecolor='#111111', bbox_inches='tight')
print(f"\nKOSPI Chart saved successfully to {save_path}")
