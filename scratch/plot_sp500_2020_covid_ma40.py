import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

plt.style.use('dark_background')

# 1. 원본 데이터 로드 및 MA40 계산 (과거 데이터 포함해서 계산해야 정확함)
raw = pd.read_csv('datasets/^spx_d_1980.csv', index_col=0, parse_dates=True)
week = [g for n, g in raw.groupby(pd.Grouper(freq='W'))]
df_date, df_close, df_vol = [], [], []
for d in week:
    if len(d) > 0:
        df_date.append(d.index.max())
        df_close.append(d['Close'][d.index.max()])
        df_vol.append(d['VOL_4_Close'][d.index.max()] if 'VOL_4_Close' in d.columns else np.nan)
        
weekly_raw = pd.DataFrame({'Close': df_close, 'Real_Vol': df_vol}, index=df_date)
# 40주 이동평균 계산
weekly_raw['MA40'] = weekly_raw['Close'].rolling(window=40).mean()

# 2. 모델 예측 데이터 로드
df = pd.read_csv('output/SP500.csv')
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# 2019 하반기 ~ 2021 하반기
start_date = '2019-07-01'
end_date = '2021-12-31'
mask = (df.index >= start_date) & (df.index <= end_date)
tdf = df.loc[mask].copy()

# 데이터 병합
tdf = tdf.join(weekly_raw[['Close', 'Real_Vol', 'MA40']], how='left')
price_col = 'Close'

# 지표 산출
dir_cols = [
    'SP500_M1980_F6', 'SP500_M1980_F12', 'SP500_M1980_F24',
    'SP500_M2000_F6', 'SP500_M2000_F12', 'SP500_M2000_F24'
]
tdf['Directional_Score'] = tdf[dir_cols].mean(axis=1)

vol_cols = ['SP500_M1980_VOL4_F6', 'SP500_M2000_VOL4_F6']
tdf['Volatility_Score'] = tdf[vol_cols].mean(axis=1)
tdf['Velocity'] = tdf['Directional_Score'].diff(periods=4)

# 3. MA40 필터 적용 로직 식별
# - Fake Alarm: 방향성 스코어 < 80 이거나 변동성 스코어 < 50 인데 주가가 MA40 위에 있음
# - True Crisis: 스코어도 무너졌고, 주가도 MA40 아래로 뚫고 내려감
fake_alarm = (tdf['Directional_Score'] < 80) & (tdf['Close'] >= tdf['MA40'])
true_crisis = (tdf['Directional_Score'] < 80) & (tdf['Close'] < tdf['MA40'])

# 4. 차트 플롯팅
fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(16, 18), gridspec_kw={'height_ratios': [2.5, 1, 1.2, 1.2]}, sharex=True)

# --- Subplot 1: Price, MA40 & Directional Score ---
ax1.plot(tdf.index, tdf[price_col], color='white', lw=2, label='S&P 500 Price')
ax1.plot(tdf.index, tdf['MA40'], color='yellow', lw=2, linestyle='--', label='MA 40 (Filter)')
ax1.set_ylabel('S&P 500 Price', color='white', fontsize=12)
ax1.tick_params(axis='y', labelcolor='white')

ax1_twin = ax1.twinx()
ax1_twin.plot(tdf.index, tdf['Directional_Score'], color='cyan', lw=2, alpha=0.8, label='Directional Score')
ax1_twin.axhline(80, color='cyan', linestyle=':', alpha=0.5) # Warning Threshold
ax1_twin.set_ylabel('Directional Score (0-100)', color='cyan', fontsize=12)
ax1_twin.tick_params(axis='y', labelcolor='cyan')

ax1.set_title('Resolving Model False Alarms with MA40 Filter', fontsize=16, fontweight='bold')
lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax1_twin.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')
ax1.grid(True, alpha=0.2)

# --- Subplot 2: Velocity ---
colors = ['lime' if x >= 0 else 'red' for x in tdf['Velocity']]
ax2.bar(tdf.index, tdf['Velocity'], width=5, color=colors, alpha=0.7)
ax2.axhline(0, color='white', lw=1)
ax2.set_ylabel('Velocity', fontsize=12)
ax2.grid(True, alpha=0.2)

# --- Subplot 3: Volatility Score (AI Pred) ---
ax3.plot(tdf.index, tdf['Volatility_Score'], color='magenta', lw=2, label='AI Volatility Score')
ax3.axhline(50, color='magenta', linestyle=':', alpha=0.5)
ax3.set_ylabel('AI Vol Score', color='magenta', fontsize=12)
ax3.legend(loc='upper left')
ax3.grid(True, alpha=0.2)

# --- Subplot 4: Real Volatility (Actual VOL_4_Close) ---
ax4.plot(tdf.index, tdf['Real_Vol'], color='orange', lw=2, label='Real Volatility')
ax4.set_ylabel('Actual Volatility', color='orange', fontsize=12)
ax4.legend(loc='upper left')
ax4.grid(True, alpha=0.2)

# MA40 기반 영역 하이라이트 표시
for ax in [ax1, ax2, ax3, ax4]:
    # True Crisis (빨간색 음영) - 코로나 때 등 MA40 하향 돌파 + 스코어 하락
    ax.fill_between(tdf.index, 0, 1, where=true_crisis, color='red', alpha=0.2, transform=ax.get_xaxis_transform())
    # Fake Alarm (노란색 빗금/음영) - 2020년 후반기 스코어는 무너졌지만 MA40 위에 있어서 무시
    ax.fill_between(tdf.index, 0, 1, where=fake_alarm, color='yellow', alpha=0.1, transform=ax.get_xaxis_transform())

# 텍스트 주석 추가 (첫 번째 차트)
# 2020-03 (진짜 위기)
crash_date = pd.to_datetime('2020-03-15')
idx1 = tdf.index.get_indexer([crash_date], method='nearest')[0]
ax1.annotate('True Crisis\n(Score < 80 AND Price < MA40)', 
             xy=(crash_date, tdf['Close'].iloc[idx1]),
             xytext=(crash_date, tdf['Close'].max()),
             arrowprops=dict(facecolor='red', shrink=0.05),
             color='red', fontsize=10, ha='center')

# 2020년 후반기 (가짜 위기)
fake_date = pd.to_datetime('2020-10-15')
idx2 = tdf.index.get_indexer([fake_date], method='nearest')[0]
ax1.annotate('False Alarm Ignored\n(Score drops, but Price > MA40)', 
             xy=(fake_date, tdf['Close'].iloc[idx2]),
             xytext=(fake_date, tdf['Close'].min() + 200),
             arrowprops=dict(facecolor='yellow', shrink=0.05),
             color='yellow', fontsize=10, ha='center')

plt.tight_layout()
out_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/SP500_MA40_Filter_Analysis.png'
plt.savefig(out_path, dpi=150)
print(f"Saved MA40 Filter Analysis Chart to {out_path}")
