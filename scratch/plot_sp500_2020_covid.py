import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

plt.style.use('dark_background')

# 1. 데이터 로드 및 기간 필터링
df = pd.read_csv('output/SP500.csv')
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# 2019 하반기 ~ 2021 하반기 (약 2년 반)
start_date = '2019-07-01'
end_date = '2021-12-31'
mask = (df.index >= start_date) & (df.index <= end_date)
tdf = df.loc[mask].copy()

# 원본 종가 및 진짜 변동성(VOL_4_Close)을 가져오기 위해 raw data 병합
raw = pd.read_csv('datasets/^spx_d_1980.csv', index_col=0, parse_dates=True)
week = [g for n, g in raw.groupby(pd.Grouper(freq='W'))]
df_date, df_close, df_vol = [], [], []
for d in week:
    if len(d) > 0:
        df_date.append(d.index.max())
        df_close.append(d['Close'][d.index.max()])
        df_vol.append(d['VOL_4_Close'][d.index.max()] if 'VOL_4_Close' in d.columns else np.nan)
weekly_raw = pd.DataFrame({'Close': df_close, 'Real_Vol': df_vol}, index=df_date)

# 기존 tdf에 병합
tdf = tdf.join(weekly_raw[['Close', 'Real_Vol']], how='left')
price_col = 'Close'

# 2. 지표 산출
# A. 최적의 방향성 스코어 (변동성 배제)
dir_cols = [
    'SP500_M1980_F6', 'SP500_M1980_F12', 'SP500_M1980_F24',
    'SP500_M2000_F6', 'SP500_M2000_F12', 'SP500_M2000_F24'
]
tdf['Directional_Score'] = tdf[dir_cols].mean(axis=1)

# B. 변동성 스코어 (AI 예측 모델 스코어)
vol_cols = ['SP500_M1980_VOL4_F6', 'SP500_M2000_VOL4_F6']
tdf['Volatility_Score'] = tdf[vol_cols].mean(axis=1)

# C. 가속도 (Velocity) - 방향성 스코어의 4주(한 달) 모멘텀 (변화량)
tdf['Velocity'] = tdf['Directional_Score'].diff(periods=4)

# 3. 차트 플롯팅 (4개의 패널)
fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(16, 18), gridspec_kw={'height_ratios': [2, 1, 1.2, 1.2]}, sharex=True)

# --- Subplot 1: Price & Directional Score ---
ax1.plot(tdf.index, tdf[price_col], color='white', lw=2, label='S&P 500 Price')
ax1.set_ylabel('S&P 500 Price', color='white', fontsize=12)
ax1.tick_params(axis='y', labelcolor='white')

ax1_twin = ax1.twinx()
ax1_twin.plot(tdf.index, tdf['Directional_Score'], color='cyan', lw=2, alpha=0.8, label='Directional Score (Avg 6)')
ax1_twin.axhline(50, color='red', linestyle='--', alpha=0.5)
ax1_twin.set_ylabel('Directional Score (0-100)', color='cyan', fontsize=12)
ax1_twin.tick_params(axis='y', labelcolor='cyan')

ax1.set_title('COVID-19 Crash Analysis (2019 H2 ~ 2021)', fontsize=16, fontweight='bold')
lines_1, labels_1 = ax1.get_legend_handles_labels()
lines_2, labels_2 = ax1_twin.get_legend_handles_labels()
ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')
ax1.grid(True, alpha=0.2)

# --- Subplot 2: Velocity (가속도) ---
colors = ['lime' if x >= 0 else 'red' for x in tdf['Velocity']]
ax2.bar(tdf.index, tdf['Velocity'], width=5, color=colors, alpha=0.7)
ax2.axhline(0, color='white', lw=1)
ax2.set_ylabel('Velocity (4W Diff)', fontsize=12)
ax2.set_title('Score Acceleration (Velocity)', fontsize=12)
ax2.grid(True, alpha=0.2)

# --- Subplot 3: Volatility Score (AI Pred) ---
ax3.plot(tdf.index, tdf['Volatility_Score'], color='magenta', lw=2, label='AI Volatility Score (VOL4_F6)')
ax3.axhline(50, color='red', linestyle='--', alpha=0.5)
ax3.set_ylabel('AI Vol Score (0-100)', color='magenta', fontsize=12)
ax3.set_title('AI Volatility Engine (Risk Filter)', fontsize=12)
ax3.legend(loc='upper left')
ax3.grid(True, alpha=0.2)

# --- Subplot 4: Real Volatility (Actual VOL_4_Close) ---
ax4.plot(tdf.index, tdf['Real_Vol'], color='orange', lw=2, label='Real Volatility (VOL_4_Close)')
ax4.set_ylabel('Actual Volatility', color='orange', fontsize=12)
ax4.set_title('Real Market Volatility Indicator', fontsize=12)
ax4.legend(loc='upper left')
ax4.grid(True, alpha=0.2)

# COVID 폭락 시점 강조 (2020년 2월 말 ~ 3월 말)
for ax in [ax1, ax2, ax3, ax4]:
    ax.axvspan(pd.to_datetime('2020-02-19'), pd.to_datetime('2020-03-23'), color='red', alpha=0.15)

plt.tight_layout()
out_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/COVID19_SP500_Analysis_v2.png'
plt.savefig(out_path, dpi=150)
print(f"Saved Extended COVID-19 Period Analysis Chart to {out_path}")
