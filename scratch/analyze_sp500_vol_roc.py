import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os

plt.style.use('dark_background')

# 1. Load Data
df = pd.read_csv('output/SP500.csv')
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

print("Available Columns in SP500.csv:")
cols = [c for c in df.columns if 'SP500_' in c]
for c in cols:
    print(f" - {c}")

# Identify features
dir_features = [
    'SP500_M1980_F6', 'SP500_M1980_F12', 'SP500_M1980_F24',
    'SP500_M2000_F6', 'SP500_M2000_F12', 'SP500_M2000_F24'
]

# Try to find the specific VOL4 features the user mentioned
vol_features = [c for c in df.columns if 'VOL4' in c]
if not vol_features:
    print("\nWARNING: No VOL4 features found. Falling back to VOL_12 features if present.")
    vol_features = [c for c in df.columns if 'VOL' in c]

print(f"\nUsing Directional Features ({len(dir_features)}): {dir_features}")
print(f"Using Volatility Features ({len(vol_features)}): {vol_features}")

# Create Target (Future 50W Return)
raw = pd.read_csv('datasets/^spx_d_1980.csv', index_col=0, parse_dates=True)
week = [g for n, g in raw.groupby(pd.Grouper(freq='W'))]
df_date, df_close = [], []
for d in week:
    if len(d) > 0:
        df_date.append(d.index.max())
        df_close.append(d['Close'][d.index.max()])
weekly_raw = pd.DataFrame({'Close': df_close}, index=df_date)
weekly_raw['Future_50W_Return'] = weekly_raw['Close'].shift(-50) / weekly_raw['Close'] - 1.0
weekly_raw['Target_Up'] = (weekly_raw['Future_50W_Return'] > 0).astype(int)

# Merge
all_features = dir_features + vol_features
merged = df.join(weekly_raw[['Future_50W_Return', 'Target_Up']], how='inner')
merged = merged.dropna(subset=all_features + ['Target_Up'])

print(f"\nValid Data Points after dropping NaNs: {len(merged)}")

if len(merged) < 50:
    print("Not enough data to run ROC-AUC comparison.")
    import sys; sys.exit(1)

# Split Train/Test (Test from 2020 onwards)
train_df = merged[merged.index < '2020-01-01']
test_df = merged[merged.index >= '2020-01-01']

y_train = train_df['Target_Up']
y_test = test_df['Target_Up']

# Helper function to get ROC-AUC using simple Logistic Regression ensembling
def get_roc_auc(feature_list, name):
    X_train = train_df[feature_list]
    X_test = test_df[feature_list]
    
    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)
    
    # Predict probabilities for the positive class
    preds = model.predict_proba(X_test)[:, 1]
    
    auc = roc_auc_score(y_test, preds)
    fpr, tpr, _ = roc_curve(y_test, preds)
    
    print(f"{name} ROC-AUC: {auc:.4f}")
    return fpr, tpr, auc, preds

fig, ax = plt.subplots(figsize=(10, 8))

# Scenario 1: Directional Only (기존방식)
fpr1, tpr1, auc1, _ = get_roc_auc(dir_features, "1. Directional Only (Existing)")
ax.plot(fpr1, tpr1, label=f'Directional Only (AUC: {auc1:.4f})', color='royalblue', lw=2)

# Scenario 2: Integrated (방향성 + 변동성)
if vol_features:
    fpr2, tpr2, auc2, _ = get_roc_auc(dir_features + vol_features, "2. Integrated (Dir + Vol)")
    ax.plot(fpr2, tpr2, label=f'Integrated (AUC: {auc2:.4f})', color='lime', lw=2)

# Scenario 3: Volatility Only (변동성 전용)
if vol_features:
    fpr3, tpr3, auc3, preds3 = get_roc_auc(vol_features, "3. Volatility Only")
    ax.plot(fpr3, tpr3, label=f'Volatility Only (AUC: {auc3:.4f})', color='magenta', lw=2, linestyle='--')
    
    # 대표님이 원했던 "변동성 지표만 이용해서 스코어 추출"
    # 변동성 전용 스코어 플롯도 별도로 그리기 위해 데이터 저장
    test_df['Vol_Only_Score'] = preds3 * 100

ax.plot([0, 1], [0, 1], 'r--', lw=1, alpha=0.5)
ax.set_title("S&P 500 ROC-AUC Comparison (Test Period: 2020~2025)", fontsize=14)
ax.set_xlabel("False Positive Rate")
ax.set_ylabel("True Positive Rate")
ax.legend(loc='lower right', fontsize=12)
ax.grid(True, alpha=0.2)

out_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/ROC_AUC_Volatility_Comparison.png'
plt.tight_layout()
plt.savefig(out_path, dpi=150)
print(f"\nSaved ROC-AUC Comparison chart to {out_path}")

# 변동성 전용 스코어 궤적 차트 (사용자 요구사항 2번)
if vol_features:
    fig2, ax2 = plt.subplots(figsize=(14, 6))
    
    # Try SP500_Close or just use raw's Close
    if 'SP500_Close' in test_df.columns:
        price_col = 'SP500_Close'
    else:
        # fallback to the weekly_raw merged column if we brought it over
        test_df = test_df.join(weekly_raw[['Close']], how='left')
        price_col = 'Close'
        
    ax2.plot(test_df.index, test_df[price_col], color='white', label='S&P 500 Price')
    ax3 = ax2.twinx()
    ax3.plot(test_df.index, test_df['Vol_Only_Score'], color='magenta', alpha=0.6, label='Vol Only Score (0~100)')
    ax3.axhline(50, color='red', linestyle='--', alpha=0.5)
    
    ax2.set_title("S&P 500 Price vs Volatility-Only Extracted Score (2020~)", fontsize=14)
    ax2.legend(loc='upper left')
    ax3.legend(loc='upper right')
    
    out_path2 = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/Volatility_Only_Score_Trajectory.png'
    plt.tight_layout()
    plt.savefig(out_path2, dpi=150)
    print(f"Saved Volatility Only Score Trajectory to {out_path2}")
