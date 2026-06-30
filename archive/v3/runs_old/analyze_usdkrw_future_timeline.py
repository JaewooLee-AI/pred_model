import pandas as pd
import numpy as np

filepath = '/Users/jwlee/project/pred_model/V3/models/USDKRW.csv'
df = pd.read_csv(filepath)
df['Date'] = pd.to_datetime(df['Date'])
df.set_index('Date', inplace=True)

# 뷰어와 동일한 미래 궤적 시뮬레이션 구현
last_valid_idx = df['USDKRW_Close'].last_valid_index()
df_future = df.loc[last_valid_idx:].copy()

last_close = df_future.loc[last_valid_idx, 'USDKRW_Close']
future_mask = df_future.index > last_valid_idx

if future_mask.any():
    future_scores = df_future.loc[future_mask, 'USDKRW_M2000_F24'].ffill()
    score_diff = future_scores.diff().fillna(0).values
    oracle_trajectory = last_close + np.cumsum(score_diff * 5.0)
    df_future.loc[future_mask, 'USDKRW_Close'] = oracle_trajectory

df_future['USDKRW_Close'] = df_future['USDKRW_Close'].ffill().bfill()
df_future['Trend_Weighted_Score'] = df_future['Trend_Weighted_Score'].ffill().bfill()
df_future['Velocity_F12'] = df_future['USDKRW_M2000_F12'].diff(4).ffill().bfill()

# 2026년 6월 이후 데이터 분석
df_analysis = df_future.loc['2026-06-01':'2027-06-30'].copy()

# 주간(Weekly) 단위로 리샘플링하여 추세 확인
weekly_df = df_analysis.resample('W').agg({
    'USDKRW_Close': 'last',
    'Trend_Weighted_Score': 'mean',
    'Velocity_F12': 'mean'
})

print('=== USDKRW 미래 타임라인 분석 (2026.06 ~ 2027.06) ===')
print(weekly_df.to_string())

# 주요 변곡점 탐색
peak_close = df_analysis['USDKRW_Close'].max()
peak_date = df_analysis['USDKRW_Close'].idxmax()

score_drop_mask = df_analysis['Trend_Weighted_Score'] < 40
if score_drop_mask.any():
    first_drop_date = df_analysis[score_drop_mask].index[0]
else:
    first_drop_date = "N/A"
    
negative_vel_mask = df_analysis['Velocity_F12'] < 0
if negative_vel_mask.any():
    first_neg_vel_date = df_analysis[negative_vel_mask].index[0]
else:
    first_neg_vel_date = "N/A"

print('\n=== 핵심 변곡점 ===')
print(f"환율 정점(오버슈팅 극단): {peak_date.strftime('%Y-%m-%d')} ({peak_close:.1f} 원)")
print(f"앙상블 스코어 40점 붕괴 (하락장 진입 시그널): {first_drop_date.strftime('%Y-%m-%d') if isinstance(first_drop_date, pd.Timestamp) else first_drop_date}")
print(f"가속도(Velocity) 마이너스 전환 (강력한 강세장 시작): {first_neg_vel_date.strftime('%Y-%m-%d') if isinstance(first_neg_vel_date, pd.Timestamp) else first_neg_vel_date}")

