import pandas as pd
import numpy as np

filepath = '/Users/jwlee/project/pred_model/V3/models/SP500.csv'
df = pd.read_csv(filepath)
df['Date'] = pd.to_datetime(df['Date'])

vol_col = 'SP500_M1980_VOL4_F6' if 'SP500_M1980_VOL4_F6' in df.columns else df.columns[-2]
df['R_VOL'] = df[vol_col]

print("=========================================================================")
print("  SP500 VOL4 롤링 기반 재분석 (AND 로직 전환을 위한 사전 탐색)")
print("=========================================================================")

# 1. VOL 롤링 평균별 리먼/코로나 구간 최저점 확인
roll_windows = [4, 8, 12, 24]

for w in roll_windows:
    df[f'VOL_MA_{w}'] = df['R_VOL'].rolling(w).mean().fillna(100.0)

mask_lehman = (df['Date'] >= '2008-01-01') & (df['Date'] <= '2008-12-31')
mask_covid = (df['Date'] >= '2020-02-01') & (df['Date'] <= '2020-04-30')
mask_2013 = (df['Date'] >= '2013-01-01') & (df['Date'] <= '2013-12-31')
mask_2022 = (df['Date'] >= '2022-01-01') & (df['Date'] <= '2022-12-31')

print("\n[리먼 폭락 (2008)] 최저 롤링 VOL")
for w in roll_windows:
    print(f"  - {w}주 롤링 Min: {df.loc[mask_lehman, f'VOL_MA_{w}'].min():.1f}")

print("\n[2022 하락장] 최저 롤링 VOL")
for w in roll_windows:
    print(f"  - {w}주 롤링 Min: {df.loc[mask_2022, f'VOL_MA_{w}'].min():.1f}")

print("\n[대세 상승장 (2013)] 최저 롤링 VOL (이 값보다 TH가 낮아야 휩쏘 방지)")
for w in roll_windows:
    print(f"  - {w}주 롤링 Min: {df.loc[mask_2013, f'VOL_MA_{w}'].min():.1f}")

# M1980 이격 지표(F12 - F24) 롤링 분석
df['M1980_Diff_Raw'] = df['SP500_M1980_F12'] - df['SP500_M1980_F24']
for w in roll_windows:
    df[f'M1980_Diff_MA_{w}'] = df['M1980_Diff_Raw'].rolling(w).mean().fillna(0)

print("\n[M1980 (F12-F24) 롤링 최소값 비교]")
print(f"  - 리먼(2008) 12주 롤링 Min: {df.loc[mask_lehman, 'M1980_Diff_MA_12'].min():.1f}")
print(f"  - 2022하락장 12주 롤링 Min: {df.loc[mask_2022, 'M1980_Diff_MA_12'].min():.1f}")
print(f"  - 2013상승장 12주 롤링 Min: {df.loc[mask_2013, 'M1980_Diff_MA_12'].min():.1f}")
