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
    print("========== KOSPI Trend (Kill-Switch) Update ==========")
    
    # 데이터 로드
    base_dir = '/Users/jwlee/project/pred_model/V3/models'
    filepath = os.path.join(base_dir, 'KOSPI.csv')
    
    if not os.path.exists(filepath):
        print(f"Error: 파일을 찾을 수 없습니다. ({filepath})")
        return
        
    df = pd.read_csv(filepath)
    print(f"로드 완료: {len(df)} 행")
    
    # ---------------------------------------------------------
    # [로직 1] CASE 3 장기 뷰 세대 간 충돌 방어 (거시적 붕괴)
    # 파라미터: (KOSPI_M1980_F24 - KOSPI_M2000_F24) 미분값, Roll 12, TH -8.0, Ignore 4
    # ---------------------------------------------------------
    d_case3 = (df['KOSPI_M1980_F24'] - df['KOSPI_M2000_F24']).diff()
    ma_case3 = d_case3.rolling(12).mean().fillna(0)
    state_case3 = np.where(ma_case3 <= -8.0, 0, 1)
    df['L1_CASE3'] = apply_spike_filter(state_case3, 4)
    
    # ---------------------------------------------------------
    # [로직 2] M2000 단기 가속도 (최신 트렌드 붕괴)
    # 파라미터: (KOSPI_M2000_F12 - KOSPI_M2000_F24) 미분값, Roll 8, TH -5.0, Ignore 4
    # ---------------------------------------------------------
    d_m2000 = (df['KOSPI_M2000_F12'] - df['KOSPI_M2000_F24']).diff()
    ma_m2000 = d_m2000.rolling(8).mean().fillna(0)
    state_m2000 = np.where(ma_m2000 <= -5.0, 0, 1)
    df['L2_M2000'] = apply_spike_filter(state_m2000, 4)
    
    # ---------------------------------------------------------
    # 최종 앙상블: 2-way AND 로직 (둘 다 위험(0)일 때만 대피, 보수적 방어)
    # ---------------------------------------------------------
    # np.maximum 은 둘 다 0일 때만 0을 반환함
    df['Trend'] = np.maximum(df['L1_CASE3'], df['L2_M2000'])
    
    # 로직 중간 컬럼 정리
    df.drop(columns=['L1_CASE3', 'L2_M2000'], inplace=True)
    
    # 결과 저장
    df.to_csv(filepath, index=False)
    print(f"완료! KOSPI.csv 파일에 'Trend' 컬럼 업데이트가 성공적으로 적용되었습니다.")

if __name__ == '__main__':
    main()
