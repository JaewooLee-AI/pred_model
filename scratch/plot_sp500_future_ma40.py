import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

plt.style.use('dark_background')

# 1. 원본 데이터 로드 및 MA40 계산
raw = pd.read_csv('datasets/^spx_d_1980.csv', index_col=0, parse_dates=True)
week = [g for n, g in raw.groupby(pd.Grouper(freq='W'))]
df_date, df_close, df_vol = [], [], []
for d in week:
    if len(d) > 0:
        df_date.append(d.index.max())
        df_close.append(d['Close'][d.index.max()])
        df_vol.append(d['VOL_4_Close'][d.index.max()] if 'VOL_4_Close' in d.columns else np.nan)
        
weekly_raw = pd.DataFrame({'Close': df_close, 'Real_Vol': df_vol}, index=df_date)
weekly_raw['MA40'] = weekly_raw['Close'].rolling(window=40).mean()

# 2. 모델 예측 데이터 로드
df = pd.read_csv('output/SP500.csv')
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# 2025년 부터 미래 끝까지
start_date = '2024-10-01'  # MA40 추세를 보기 위해 2024년 말부터
tdf = df.loc[df.index >= start_date].copy()

# 데이터 병합 (미래 날짜의 경우 weekly_raw에 Close가 없을 수 있으므로 left join 유지)
tdf = tdf.join(weekly_raw[['Close', 'Real_Vol', 'MA40']], how='left')

# 미래 구간에 Close/MA40/Real_Vol 이 NaN이면, 가장 최근의 값을 점선으로 긋거나 그냥 비워둡니다.
# 여기서는 차트에 빈 공간으로 남도록 NaN을 유지합니다.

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
# 미래 구간에서는 Close가 NaN이므로 조건이 False가 되어 색칠되지 않음.
fake_alarm = (tdf['Directional_Score'] < 80) & (tdf['Close'] >= tdf['MA40'])
true_crisis = (tdf['Directional_Score'] < 80) & (tdf['Close'] < tdf['MA40'])

# 4. 차트 플롯팅
fig, (ax1, ax2, ax3, ax4) = plt.subplots(4, 1, figsize=(16, 18), gridspec_kw={'height_ratios': [2.5, 1, 1.2, 1.2]}, sharex=True)

# --- Subplot 1: Price, MA40 & Directional Score ---
ax1.plot(tdf.index, tdf['Close'], color='white', lw=2, label='S&P 500 Price (Actual)')
ax1.plot(tdf.index, tdf['MA40'], color='yellow', lw=2, linestyle='--', label='MA 40 (Filter)')
ax1.set_ylabel('S&P 500 Price', color='white', fontsize=12)
ax1.tick_params(axis='y', labelcolor='white')

ax1_twin = ax1.twinx()
ax1_twin.plot(tdf.index, tdf['Directional_Score'], color='cyan', lw=2, alpha=0.8, label='Predicted Dir Score (Avg 6)')
ax1_twin.axhline(80, color='cyan', linestyle=':', alpha=0.5) 
ax1_twin.set_ylabel('Dir Score (0-100)', color='cyan', fontsize=12)
ax1_twin.tick_params(axis='y', labelcolor='cyan')

ax1.set_title('S&P 500 Current & Future Trajectory (2025 ~ Future)', fontsize=16, fontweight='bold')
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
ax3.plot(tdf.index, tdf['Volatility_Score'], color='magenta', lw=2, label='AI Predicted Volatility Score')
ax3.axhline(50, color='magenta', linestyle=':', alpha=0.5)
ax3.set_ylabel('AI Vol Score', color='magenta', fontsize=12)
ax3.legend(loc='upper left')
ax3.grid(True, alpha=0.2)

# --- Subplot 4: Real Volatility (Actual VOL_4_Close) ---
ax4.plot(tdf.index, tdf['Real_Vol'], color='orange', lw=2, label='Real Volatility (Actual)')
ax4.set_ylabel('Actual Volatility', color='orange', fontsize=12)
ax4.legend(loc='upper left')
ax4.grid(True, alpha=0.2)

# MA40 기반 영역 하이라이트 표시
for ax in [ax1, ax2, ax3, ax4]:
    ax.fill_between(tdf.index, 0, 1, where=true_crisis, color='red', alpha=0.2, transform=ax.get_xaxis_transform())
    ax.fill_between(tdf.index, 0, 1, where=fake_alarm, color='yellow', alpha=0.1, transform=ax.get_xaxis_transform())

# 미래 시점 분리선 표시 (현재 날짜인 2026-05 부근)
last_actual_date = tdf['Close'].dropna().index[-1]
for ax in [ax1, ax2, ax3, ax4]:
    ax.axvline(last_actual_date, color='white', linestyle='--', alpha=0.6)
    if ax == ax1:
        ax.text(last_actual_date, ax.get_ylim()[1]*0.95, '  Today / Future ->', color='white', fontsize=12, fontweight='bold')

plt.tight_layout()
out_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/SP500_Future_Trajectory_4Panel.png'
plt.savefig(out_path, dpi=150)
print(f"Saved S&P 500 Future Trajectory Chart to {out_path}")
