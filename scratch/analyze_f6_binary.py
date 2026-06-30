import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.style.use('dark_background')

# 1. 데이터 로드
df = pd.read_csv('output/SP500.csv')
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# 원본 데이터 로드 (미래 상승/하락 타겟을 알기 위함)
raw = pd.read_csv('datasets/^spx_d_1980.csv', index_col=0, parse_dates=True)
week = [g for n, g in raw.groupby(pd.Grouper(freq='W'))]
df_date, df_close = [], []
for d in week:
    if len(d) > 0:
        df_date.append(d.index.max())
        df_close.append(d['Close'][d.index.max()])
weekly_raw = pd.DataFrame({'Close': df_close}, index=df_date)

# 50주(약 1년) 뒤의 수익률을 미래 타겟으로 설정 (M1980_F6 모델의 학습 목표)
weekly_raw['Future_50W_Return'] = weekly_raw['Close'].shift(-50) / weekly_raw['Close'] - 1.0
weekly_raw['Target_Up'] = (weekly_raw['Future_50W_Return'] > 0).astype(int)

# 데이터 병합
merged = df.join(weekly_raw[['Future_50W_Return', 'Target_Up']], how='inner')
merged.dropna(subset=['SP500_M1980_F6', 'Future_50W_Return'], inplace=True)

f6 = merged['SP500_M1980_F6']
target = merged['Target_Up']

print("=== S&P 500 M1980_F6 Data Distribution ===")
print(f"Total Samples: {len(f6)}")
print(f"Mean Score: {f6.mean():.2f}")
print(f"0 Score Count: {(f6 == 0).sum()} ({((f6 == 0).sum()/len(f6))*100:.1f}%)")
print(f"100 Score Count: {(f6 == 100).sum()} ({((f6 == 100).sum()/len(f6))*100:.1f}%)")

# 2. 분포 시각화
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))
ax1.hist(f6, bins=20, color='cyan', edgecolor='black')
ax1.set_title('SP500 M1980_F6 Score Distribution', fontsize=14)
ax1.set_xlabel('F6 Score (0~100)')
ax1.set_ylabel('Frequency')

# 3. Binary 변환 (80 기준) 및 성능 분석
threshold = 80
merged['F6_Binary'] = (merged['SP500_M1980_F6'] >= threshold).astype(int)

# 대표님의 가설: F6 리버스 사용 
# (F6 < 80 이면 상승장 예측, F6 >= 80 이면 하락장/조정장 예측)
merged['F6_Reverse_Pred'] = (merged['SP500_M1980_F6'] < threshold).astype(int)

# Accuracy 계산
from sklearn.metrics import confusion_matrix

print(f"\n=== Binary Analysis (Threshold: {threshold}) ===")
print("1. Standard Forward Logic (>= 80 is Up, < 80 is Down)")
forward_acc = (merged['F6_Binary'] == merged['Target_Up']).mean()
print(f"Accuracy: {forward_acc*100:.2f}%")

print("\n2. Reverse Logic (< 80 is Up, >= 80 is Down) - As Suggested by User")
reverse_acc = (merged['F6_Reverse_Pred'] == merged['Target_Up']).mean()
print(f"Accuracy: {reverse_acc*100:.2f}%")

# Confusion Matrix for Reverse Logic
cm = confusion_matrix(merged['Target_Up'], merged['F6_Reverse_Pred'])
cax = ax2.matshow(cm, cmap='Blues')
fig.colorbar(cax, ax=ax2)
ax2.set_xticklabels([''] + ['Pred Down', 'Pred Up'])
ax2.set_yticklabels([''] + ['Actual Down', 'Actual Up'])
for (i, j), val in np.ndenumerate(cm):
    ax2.text(j, i, f'{val}', ha='center', va='center', color='red' if cm[i, j] > cm.max()/2 else 'black', fontsize=14, fontweight='bold')
ax2.set_title(f'Confusion Matrix (Reverse Logic, Thresh={threshold})', pad=20)

plt.tight_layout()
plt.savefig('/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/F6_Distribution_Binary_Analysis.png', dpi=150)
print("\nSaved Distribution Chart.")
