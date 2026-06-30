import pandas as pd
import numpy as np
import os

def apply_spike_filter(states, max_ignore_len):
    """
    단방향 스파이크 필터:
    위험(0) 신호가 연속으로 `max_ignore_len` 기간을 초과해서 발생할 때만 진짜 0으로 인정하고,
    그보다 짧게 발생한 0(가짜 패닉)은 1(안전)로 무시한다.
    안전(1) 신호는 발생하는 즉시 인정한다.
    """
    if len(states) == 0: return states
    
    # pandas Series로 변환
    s = pd.Series(states)
    
    # 0이 연속으로 max_ignore_len + 1 번 이상 나와야만 0을 인정
    # 즉, 과거 max_ignore_len + 1 기간 동안의 최대값(max)이 0이어야 함
    # (하나라도 1이 있으면 1로 간주)
    window_size = max_ignore_len + 1
    
    # rolling max 계산 (min_periods=1로 하여 극초기 데이터 보존)
    filtered = s.rolling(window=window_size, min_periods=1).max()
    
    return filtered.to_numpy()

def main():
    print("========== S&P500 Trend (Kill-Switch) Update ==========")
    
    # 데이터 로드
    base_dir = '/Users/jwlee/project/pred_model/V3/models'
    filepath = os.path.join(base_dir, 'SP500.csv')
    
    if not os.path.exists(filepath):
        print(f"Error: 파일을 찾을 수 없습니다. ({filepath})")
        return
        
    df = pd.read_csv(filepath)
    print(f"로드 완료: {len(df)} 행")
    
    # ---------------------------------------------------------
    # [로직 1] VOL4 단기 패닉 방어 (예측 확률 2.0 이하 시 위험)
    # ---------------------------------------------------------
    vol_col = 'SP500_M1980_VOL4_F6' if 'SP500_M1980_VOL4_F6' in df.columns else df.columns[-2]
    raw_vol = np.where(df[vol_col] <= 2.0, 0, 1)
    
    # ---------------------------------------------------------
    # [로직 2] M1980 단기-장기 이격도 가속도 방어 (Roll 4, TH -25.0)
    # ---------------------------------------------------------
    d_1980 = (df['SP500_M1980_F12'] - df['SP500_M1980_F24']).diff()
    ma_1980 = d_1980.rolling(4).mean().fillna(0)
    raw_1980 = np.where(ma_1980 <= -25.0, 0, 1)
    
    # ---------------------------------------------------------
    # [로직 3] CASE 3 장기 뷰 세대 간 충돌 방어 (Roll 10, TH -15.0)
    # ---------------------------------------------------------
    d_case3 = (df['SP500_M1980_F24'] - df['SP500_M2000_F24']).diff()
    ma_case3 = d_case3.rolling(10).mean().fillna(0)
    raw_case3 = np.where(ma_case3 <= -15.0, 0, 1)
    
    # ---------------------------------------------------------
    # 최종 앙상블: 3-way OR 로직 후 '통합 Spike Filter (8주)' 적용
    # ---------------------------------------------------------
    raw_trend = np.minimum(raw_vol, np.minimum(raw_1980, raw_case3))
    df['Trend'] = apply_spike_filter(raw_trend, 8)
    
    # 결과 저장
    df.to_csv(filepath, index=False)
    print(f"완료! SP500.csv 파일에 'Trend' 컬럼 업데이트가 성공적으로 적용되었습니다.")

if __name__ == '__main__':
    main()
