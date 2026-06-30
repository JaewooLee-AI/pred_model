import pandas as pd
import numpy as np

df = pd.read_csv('/Users/jwlee/project/pred_model/V3/models/USDKRW.csv')
df['Date'] = pd.to_datetime(df['Date'])

# USDKRW에 M2000이 없을 수도 있으므로 확인 (이전 작업에서 KOSPI처럼 복구되었는지)
if 'USDKRW_M2000_F24' not in df.columns:
    print('USDKRW_M2000_F24 컬럼이 존재하지 않아 M1980과 완전히 동일합니다.')
else:
    df.dropna(subset=['USDKRW_Close', 'USDKRW_M1980_F24', 'USDKRW_M2000_F24'], inplace=True)

    # 1. 24주 모멘텀(수익률)과 스코어 변화량 간의 상관관계
    df['Return_24w'] = df['USDKRW_Close'].pct_change(24)
    df['M1980_Diff'] = df['USDKRW_M1980_F24'].diff(24)
    df['M2000_Diff'] = df['USDKRW_M2000_F24'].diff(24)

    corr_1980 = df['Return_24w'].corr(df['M1980_Diff'])
    corr_2000 = df['Return_24w'].corr(df['M2000_Diff'])

    # 2. 민감도(표준편차)
    std_1980 = df['USDKRW_M1980_F24'].std()
    std_2000 = df['USDKRW_M2000_F24'].std()

    print('=== USDKRW Engine Comparison ===')
    print(f'M1980 vs 환율 상관계수: {corr_1980:.4f} | 변동폭(Std): {std_1980:.2f}')
    print(f'M2000 vs 환율 상관계수: {corr_2000:.4f} | 변동폭(Std): {std_2000:.2f}')

    # 환율에서는 '폭등(환율 상승)'이 위험구간임. 스코어가 낮아질 때 환율이 오름.
    mask_danger = df['Trend_Score_Final'] >= 2
    df_danger = df[mask_danger]
    if len(df_danger) > 0:
        zero_1980 = (df_danger['USDKRW_M1980_F24'] < 20).mean() * 100
        zero_2000 = (df_danger['USDKRW_M2000_F24'] < 20).mean() * 100
        print(f'위험구간(Heatmap>=2)에서 강한 경고(<20점) 발생 비율 - M1980: {zero_1980:.1f}% vs M2000: {zero_2000:.1f}%')
    else:
        print('위험구간 샘플 부족')
