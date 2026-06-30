import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import find_peaks

plt.style.use('dark_background')

# 1. Load Data
df = pd.read_csv('output/SP500.csv')
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

raw = pd.read_csv('datasets/^spx_d_1980.csv', index_col=0, parse_dates=True)
week = [g for n, g in raw.groupby(pd.Grouper(freq='W'))]
df_date, df_close, df_vol = [], [], []
for d in week:
    if len(d) > 0:
        df_date.append(d.index.max())
        df_close.append(d['Close'][d.index.max()])
        df_vol.append(d['VOL_4_Close'][d.index.max()] if 'VOL_4_Close' in d.columns else np.nan)

weekly_raw = pd.DataFrame({'Close': df_close, 'Real_Vol': df_vol}, index=df_date)
df = df.join(weekly_raw[['Close', 'Real_Vol']], how='left')

# AI 변동성 스코어
vol_cols = ['SP500_M1980_VOL4_F6', 'SP500_M2000_VOL4_F6']
df['AI_Vol_Score'] = df[vol_cols].mean(axis=1)

# 유효 데이터 필터링
df = df.dropna(subset=['AI_Vol_Score', 'Real_Vol', 'Close'])

# 2. 이벤트 정의: AI 변동성 스코어가 바닥(예: 30 이하)으로 곤두박질치는 시점
# 바닥을 찾기 위해 시그널 역전 후 peak find
inv_score = 100 - df['AI_Vol_Score']
peaks, _ = find_peaks(inv_score, height=70, distance=8) # Score <= 30, 최소 8주 간격

events = []
for p in peaks:
    event_date = df.index[p]
    
    # 4주 후 주가 변동 확인 (True Crisis vs False Alarm)
    if p + 4 < len(df):
        future_return = (df['Close'].iloc[p+4] - df['Close'].iloc[p]) / df['Close'].iloc[p]
        is_crisis = future_return < -0.05 # 4주 내에 5% 이상 하락하면 진짜 위기
    else:
        continue
        
    # 이벤트 직후 1~4주 간의 진짜 변동성 변화량
    real_vol_0 = df['Real_Vol'].iloc[p]
    vol_trends = []
    for i in range(1, 5):
        if p + i < len(df):
            vol_trends.append(df['Real_Vol'].iloc[p+i] - real_vol_0)
        else:
            vol_trends.append(np.nan)
            
    events.append({
        'Date': event_date,
        'AI_Score': df['AI_Vol_Score'].iloc[p],
        'Is_Crisis': is_crisis,
        'Future_Return': future_return,
        'Vol_Diff_1W': vol_trends[0],
        'Vol_Diff_2W': vol_trends[1],
        'Vol_Diff_3W': vol_trends[2],
        'Vol_Diff_4W': vol_trends[3],
    })

event_df = pd.DataFrame(events)

if len(event_df) == 0:
    print("No events found.")
    import sys; sys.exit(0)

true_crises = event_df[event_df['Is_Crisis'] == True]
false_alarms = event_df[event_df['Is_Crisis'] == False]

print(f"Total AI Volatility Alarms (Score <= 30): {len(event_df)}")
print(f"True Crises (Market crashed >5% in 4W): {len(true_crises)}")
print(f"False Alarms (Market recovered or dipped lightly): {len(false_alarms)}")

# 3. 평균 변동성 추이 플롯팅
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

x = [1, 2, 3, 4]
if len(true_crises) > 0:
    y_true = [true_crises['Vol_Diff_1W'].mean(), true_crises['Vol_Diff_2W'].mean(), 
              true_crises['Vol_Diff_3W'].mean(), true_crises['Vol_Diff_4W'].mean()]
    ax1.plot(x, y_true, marker='o', color='red', lw=3, label=f'True Crisis ({len(true_crises)} events)')
    
if len(false_alarms) > 0:
    y_false = [false_alarms['Vol_Diff_1W'].mean(), false_alarms['Vol_Diff_2W'].mean(), 
               false_alarms['Vol_Diff_3W'].mean(), false_alarms['Vol_Diff_4W'].mean()]
    ax1.plot(x, y_false, marker='o', color='yellow', lw=3, label=f'False Alarm ({len(false_alarms)} events)')

ax1.axhline(0, color='white', linestyle='--', alpha=0.5)
ax1.set_xticks(x)
ax1.set_xticklabels(['Week +1', 'Week +2', 'Week +3', 'Week +4'])
ax1.set_title('Average Change in REAL Volatility after AI Alarm', fontsize=14)
ax1.set_ylabel('Change in Real Volatility (VOL_4_Close)', fontsize=12)
ax1.legend(fontsize=12)
ax1.grid(True, alpha=0.2)

# 개별 이벤트 플롯팅 (분산 확인)
for idx, row in true_crises.iterrows():
    ax2.plot(x, [row['Vol_Diff_1W'], row['Vol_Diff_2W'], row['Vol_Diff_3W'], row['Vol_Diff_4W']], color='red', alpha=0.2)
for idx, row in false_alarms.iterrows():
    ax2.plot(x, [row['Vol_Diff_1W'], row['Vol_Diff_2W'], row['Vol_Diff_3W'], row['Vol_Diff_4W']], color='yellow', alpha=0.2)
    
ax2.axhline(0, color='white', linestyle='--', alpha=0.5)
ax2.set_xticks(x)
ax2.set_xticklabels(['Week +1', 'Week +2', 'Week +3', 'Week +4'])
ax2.set_title('Individual Trajectories of Real Volatility', fontsize=14)
ax2.grid(True, alpha=0.2)

out_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/Volatility_Lead_Lag_Analysis.png'
plt.tight_layout()
plt.savefig(out_path, dpi=150)
print(f"\nSaved Lead-Lag Analysis Chart to {out_path}")
