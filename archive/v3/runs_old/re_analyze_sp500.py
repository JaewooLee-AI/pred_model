import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

filepath = '/Users/jwlee/project/pred_model/V3/models/SP500.csv'
df = pd.read_csv(filepath)
df['Date'] = pd.to_datetime(df['Date'])

vol_col = 'SP500_M1980_VOL4_F6' if 'SP500_M1980_VOL4_F6' in df.columns else df.columns[-2]

# 1. 원본 VOL 확률값
df['R_VOL'] = df[vol_col]

# 2. M1980 (F12 - F24) 확률 차이의 Diff (Roll 4)
d_1980 = (df['SP500_M1980_F12'] - df['SP500_M1980_F24']).diff()
df['R_1980_Diff'] = d_1980.rolling(4).mean().fillna(0)

# 3. M1980_F24 vs M2000_F24 확률 차이의 Diff (Roll 10)
d_case3 = (df['SP500_M1980_F24'] - df['SP500_M2000_F24']).diff()
df['R_CASE3_Diff'] = d_case3.rolling(10).mean().fillna(0)

periods = {
    '1. 닷컴 폭락 (2000-09 ~ 2001-12)': ('2000-09-01', '2001-12-31'),
    '2. 리먼 폭락 (2008-01 ~ 2008-12)': ('2008-01-01', '2008-12-31'),
    '3. 코로나 폭락 (2020-02 ~ 2020-04)': ('2020-02-15', '2020-04-30'),
    '4. 2022년 하락장 (2022-01 ~ 2022-12)': ('2022-01-01', '2022-12-31'),
    '5. 2013년 대세 상승장 [위험구간] (2013-01 ~ 2013-12)': ('2013-01-01', '2013-12-31'),
    '6. 2014년 대세 상승장 (2014-01 ~ 2014-12)': ('2014-01-01', '2014-12-31')
}

def apply_spike_filter_unidirectional(states, max_ignore_len):
    if len(states) == 0: return states
    s = pd.Series(states)
    window_size = max_ignore_len + 1
    return s.rolling(window=window_size, min_periods=1).max().to_numpy()

print("=========================================================")
print("  Grid Search: 파라미터 최적화 (확률 스케일 기준)")
print("=========================================================")

# 후보군 설정
vol_ths = [2.0]
d1980_ths = [-25.0, -30.0]
c3_ths = [-10.0, -15.0]
spike_lens = [4, 6, 8, 10]

best_params = []

for v_th in vol_ths:
    for d_th in d1980_ths:
        for c_th in c3_ths:
            for s_len in spike_lens:
                
                raw_vol = np.where(df['R_VOL'] <= v_th, 0, 1)
                raw_1980 = np.where(df['R_1980_Diff'] <= d_th, 0, 1)
                raw_case3 = np.where(df['R_CASE3_Diff'] <= c_th, 0, 1)
                
                raw_trend = np.minimum(raw_vol, np.minimum(raw_1980, raw_case3))
                trend = apply_spike_filter_unidirectional(raw_trend, s_len)
                
                # 구간 검증
                # 1. 상승장 (전부 1이어야 함) -> 2013, 2014
                mask_2013 = (df['Date'] >= '2013-01-01') & (df['Date'] <= '2013-12-31')
                mask_2014 = (df['Date'] >= '2014-01-01') & (df['Date'] <= '2014-12-31')
                safe_2013 = np.all(trend[mask_2013] == 1)
                safe_2014 = np.all(trend[mask_2014] == 1)
                
                # 2. 폭락장 (적어도 한 주 이상 0이 떠야 함)
                mask_covid = (df['Date'] >= '2020-02-15') & (df['Date'] <= '2020-04-30')
                mask_lehman = (df['Date'] >= '2008-08-01') & (df['Date'] <= '2008-12-31')
                
                hit_covid = np.any(trend[mask_covid] == 0)
                hit_lehman = np.any(trend[mask_lehman] == 0)
                
                if safe_2013 and safe_2014 and hit_covid and hit_lehman:
                    best_params.append((v_th, d_th, c_th, s_len))

print(f"찾아낸 완벽한 파라미터 조합 수: {len(best_params)}")
if len(best_params) > 0:
    for p in best_params[:5]:
        print(f"VOL_TH: {p[0]}, 1980D_TH: {p[1]}, C3_TH: {p[2]}, SPIKE_IGNORE: {p[3]}")
else:
    print("조건을 모두 만족하는 완벽한 조합이 없습니다.")

