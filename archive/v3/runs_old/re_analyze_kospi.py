import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

filepath = '/Users/jwlee/project/pred_model/V3/models/KOSPI.csv'
df = pd.read_csv(filepath)
df['Date'] = pd.to_datetime(df['Date'])

# 1. CASE 3: M1980 장기 - M2000 장기 (Roll 12)
d_case3 = (df['KOSPI_M1980_F24'] - df['KOSPI_M2000_F24']).diff()
df['R_CASE3'] = d_case3.rolling(12).mean().fillna(0)

# 2. M2000 추세 가속도: M2000 단기 - M2000 장기 (Roll 8)
d_m2000 = (df['KOSPI_M2000_F12'] - df['KOSPI_M2000_F24']).diff()
df['R_M2000'] = d_m2000.rolling(8).mean().fillna(0)

periods = {
    '1. KOSPI 리먼 폭락 (2008-01 ~ 2008-12)': ('2008-01-01', '2008-12-31'),
    '2. KOSPI 리먼 여진 (2009-01 ~ 2009-12)': ('2009-01-01', '2009-12-31'),
    '3. KOSPI 2011년 유럽발 하락 (2011-06 ~ 2011-12)': ('2011-06-01', '2011-12-31'),
    '4. KOSPI 2017년 대세 상승장 (2017-01 ~ 2017-12)': ('2017-01-01', '2017-12-31'),
    '5. KOSPI 2020년 코로나 폭락 (2020-01 ~ 2020-04)': ('2020-01-01', '2020-04-30'),
    '6. KOSPI 2021년 유동성 랠리 (2021-01 ~ 2021-12)': ('2021-01-01', '2021-12-31')
}

print("=========================================================================")
print("  KOSPI 핵심 구간별 실제 데이터 분포 (CASE3 & M2000 확률 미분 지표)")
print("=========================================================================")

for name, (start_dt, end_dt) in periods.items():
    mask = (df['Date'] >= start_dt) & (df['Date'] <= end_dt)
    tdf = df[mask]
    if len(tdf) == 0: continue
    
    print(f"\n[{name}]")
    print(f"  - R_CASE3 (장기충돌) : Min {tdf['R_CASE3'].min():5.1f} | Mean {tdf['R_CASE3'].mean():5.1f} | Max {tdf['R_CASE3'].max():5.1f}")
    print(f"  - R_M2000 (가속도)   : Min {tdf['R_M2000'].min():5.1f} | Mean {tdf['R_M2000'].mean():5.1f} | Max {tdf['R_M2000'].max():5.1f}")

# Grid Search (AND 조건: 둘 다 특정 임계값 이하일 때 패닉)
print("\n=========================================================")
print("  Grid Search: 파라미터 최적화 (KOSPI AND 조건)")
print("=========================================================")

c3_ths = [-3.0, -4.0, -5.0, -6.0, -7.0]
m2_ths = [-3.0, -4.0, -5.0, -6.0, -7.0]
spike_lens = [4, 6]

best_params = []

def apply_spike_filter_unidirectional(states, max_ignore_len):
    if len(states) == 0: return states
    s = pd.Series(states)
    window_size = max_ignore_len + 1
    return s.rolling(window=window_size, min_periods=1).max().to_numpy()

for c_th in c3_ths:
    for m_th in m2_ths:
        for s_len in spike_lens:
            raw_c3 = np.where(df['R_CASE3'] <= c_th, 0, 1)
            raw_m2 = np.where(df['R_M2000'] <= m_th, 0, 1)
            
            raw_trend = np.maximum(raw_c3, raw_m2)
            trend = apply_spike_filter_unidirectional(raw_trend, s_len)
            
            mask_covid = (df['Date'] >= '2020-02-15') & (df['Date'] <= '2020-04-30')
            mask_lehman = (df['Date'] >= '2008-01-01') & (df['Date'] <= '2008-12-31')
            hit_covid = np.any(trend[mask_covid] == 0)
            hit_lehman = np.any(trend[mask_lehman] == 0)
            
            mask_bull = ((df['Date'] >= '2017-01-01') & (df['Date'] <= '2017-12-31')) | \
                        ((df['Date'] >= '2021-01-01') & (df['Date'] <= '2021-12-31'))
            safe_bull = np.all(trend[mask_bull] == 1)
            
            if hit_covid and hit_lehman and safe_bull:
                best_params.append((c_th, m_th, s_len))

print(f"찾아낸 완벽한 파라미터 조합 수: {len(best_params)}")
for p in best_params:
    print(f"C3_TH: {p[0]}, M2_TH: {p[1]}, SPIKE_IGNORE: {p[2]}")
