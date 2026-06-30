import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import TimeSeriesSplit
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# 1. Load Data
df = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)
df['SP500_Close'] = df['SP500_Close'].ffill()

# 2. Target (50-week forward)
df['Future_Up_50w'] = (df['SP500_Close'].shift(-50) > df['SP500_Close']).astype(int)

# 3. Features (Including F6)
df['Spread_1980'] = df['SP500_M1980_F24'] - df['SP500_M1980_F12']
df['Spread_2000'] = df['SP500_M2000_F24'] - df['SP500_M2000_F12']
df['Momentum_1980'] = df['SP500_M1980_F12'].diff() + df['SP500_M1980_F24'].diff()
df['F6_Spread_1980'] = df['SP500_M1980_F12'] - df['SP500_M1980_F6']
df['F6_Spread_2000'] = df['SP500_M2000_F12'] - df['SP500_M2000_F6']

features = [
    'SP500_M1980_F6', 'SP500_M1980_F12', 'SP500_M1980_F24',
    'SP500_M2000_F6', 'SP500_M2000_F12', 'SP500_M2000_F24',
    'Spread_1980', 'Spread_2000', 'Momentum_1980', 'F6_Spread_1980', 'F6_Spread_2000'
]

# Calculate basic rule-based ensemble (M1980 F6, F12, F24 average)
basic_ensemble = ['SP500_M1980_F6', 'SP500_M1980_F12', 'SP500_M1980_F24']
df['Ensemble_Avg'] = df[basic_ensemble].mean(axis=1)

# 4. Train XGBoost Model with TimeSeries CV
valid_mask = df['Future_Up_50w'].notna()
X_train = df.loc[valid_mask, features]
y_train = df.loc[valid_mask, 'Future_Up_50w']

tscv = TimeSeriesSplit(n_splits=5)
auc_scores = []
for train_idx, test_idx in tscv.split(X_train):
    X_tr, X_te = X_train.iloc[train_idx], X_train.iloc[test_idx]
    y_tr, y_te = y_train.iloc[train_idx], y_train.iloc[test_idx]
    m = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, missing=np.nan, random_state=42)
    m.fit(X_tr, y_tr)
    if len(np.unique(y_te)) > 1:
        auc_scores.append(roc_auc_score(y_te, m.predict_proba(X_te)[:, 1]))

print("=== ROC-AUC on History ===")
print(f"Basic Ensemble_Avg (Full Train): {roc_auc_score(y_train, df.loc[valid_mask, 'Ensemble_Avg']):.4f}")
print(f"XGB_Fast AI Model (OOF CV): {np.mean(auc_scores):.4f}")

# Train final XGB on all valid data
final_model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, missing=np.nan, random_state=42)
final_model.fit(X_train, y_train)

# 5. Predict on full dataset (scaled to 0-100)
df['XGB_Fast'] = final_model.predict_proba(df[features])[:, 1] * 100

# 6. Create Super Ensemble (Average of Rule-based and AI)
df['Super_Ensemble'] = (df['Ensemble_Avg'] + df['XGB_Fast']) / 2.0

# Calculate acceleration for Super Ensemble (20 days or 4 weeks = 1 month)
time_diff = df.index.to_series().diff().mode()[0].days
period = 20 if time_diff == 1 else 4
df['Super_Accel'] = df['Super_Ensemble'].diff(periods=period)

# 7. Future Forecast Summary
future_mask = (df.index >= '2026-06-01') & (df.index <= '2027-05-31')
future_df = df.loc[future_mask].copy()

print("\n=== Future Forecast Monthly Summary ===")
summary = future_df[['Ensemble_Avg', 'XGB_Fast', 'Super_Ensemble', 'Super_Accel']].resample('ME').mean()
print(summary)

# 8. Plotting
plt.style.use('dark_background')
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), dpi=300, sharex=True)

# Top: Scores
ax1.plot(future_df.index, future_df['Ensemble_Avg'], color='gray', linestyle='--', alpha=0.7, label='Basic Ensemble (Rule-based)')
ax1.plot(future_df.index, future_df['XGB_Fast'], color='#00ffff', linestyle='-.', alpha=0.7, label='XGB Fast AI Model')
ax1.plot(future_df.index, future_df['Super_Ensemble'], color='#ffffff', linewidth=3, label='Super Ensemble (Basic + AI)')
ax1.set_title('S&P 500 Super Ensemble Forecast (Basic Rule + XGB AI)', fontsize=16, fontweight='bold')
ax1.set_ylabel('Forecast Score (0-100)', fontsize=12)
ax1.axhline(60, color='yellow', linestyle=':', alpha=0.5)
ax1.axhline(50, color='gray', linestyle=':', alpha=0.5)
ax1.legend(loc='upper right')

# Bottom: Acceleration
ax2.bar(future_df.index, future_df['Super_Accel'], width=time_diff*0.8, color=np.where(future_df['Super_Accel'] > 0, '#55ff55', '#ff5555'), alpha=0.8, label='Super Acceleration (4-wk change)')
smoothed_accel = future_df['Super_Accel'].rolling(window=3, min_periods=1).mean()
ax2.plot(future_df.index, smoothed_accel, color='yellow', linewidth=2, label='Accel Trend')
ax2.axhline(0, color='white', linewidth=1)
ax2.set_ylabel('Acceleration', fontsize=12)
ax2.legend(loc='upper right')

fig.tight_layout()
fig.savefig('/Users/jwlee/.gemini/antigravity/brain/a66ef35c-9936-4782-8010-ba4b19924680/sp500_super_ensemble.png', bbox_inches='tight')
print("\nPlot saved to artifacts directory")
