import os
import pandas as pd
import numpy as np

def main():
    base_dir = "/Users/jwlee/project/pred_model"
    data_path = os.path.join(base_dir, "pipeline", "sp500", "outputs", "sp500_consensus_final.csv")
    
    if not os.path.exists(data_path):
        print(f"Data file not found at {data_path}")
        return
        
    df = pd.read_csv(data_path, index_col='Date', parse_dates=True).sort_index()
    df_hist = df[df['SP500_Close'].notna()].copy()
    
    # 1. 이전 스크립트에서 추출된 "스파이크 요동 구간"의 종료일 리스트
    # 2026년 예측을 제외한 과거 역사적 구간 중 대표적인 바닥 다지기/요동 구간의 실제 종료일
    reversal_periods = [
        ("1995-06-02", "1995년 조정"),
        ("2009-10-16", "금융위기 바닥"),
        ("2012-02-17", "유럽 재정위기"),
        ("2014-04-11", "테이퍼 텐트럼"),
        ("2015-07-31", "차이나 쇼크 직전"),
        ("2016-12-30", "브렉시트/미대선"),
        ("2018-07-27", "미중 무역전쟁 직전"),
        ("2020-01-17", "코로나 직전"),
        ("2021-02-26", "코로나 재확산/조정"),
        ("2023-03-30", "베어마켓 종료/SVB")
    ]
    
    results = []
    
    print("=========================================================================")
    print(" 요동(바닥다지기) 구간 종료 이후 상승 및 차기 하락 사이클 정밀 통계")
    print("=========================================================================")
    
    for end_date_str, name in reversal_periods:
        end_date = pd.to_datetime(end_date_str)
        if end_date > df_hist.index.max():
            continue
            
        # 요동 구간 종료일 이후의 데이터
        sub_df = df_hist.loc[end_date:]
        if len(sub_df) < 4:
            continue
            
        # 상승 추세 추적:
        # 종료일 가격에서 시작하여, 이후 가격이 'Peak 대비 10% 이상 하락'하는 시점이 오기 전까지의 최고점(Peak)을 검색
        start_price = sub_df['SP500_Close'].iloc[0]
        peak_price = start_price
        peak_date = end_date
        peak_idx = 0
        
        found_peak = False
        
        for i in range(len(sub_df)):
            current_price = sub_df['SP500_Close'].iloc[i]
            current_date = sub_df.index[i]
            
            if current_price > peak_price:
                peak_price = current_price
                peak_date = current_date
                peak_idx = i
                
            # 최고가 대비 낙폭 계산
            dd = (current_price / peak_price - 1)
            
            # Peak 대비 10% 이상 하락이 발생했거나, 데이터 끝에 도달했을 때
            if dd <= -0.10:
                found_peak = True
                break
                
        # 만약 역사적 데이터 끝까지 10% 하락이 없었다면, 그냥 전체 기간 내 최고점을 Peak로 설정
        if not found_peak:
            # 남은 기간 중 최고점 검색
            peak_idx_loc = sub_df['SP500_Close'].argmax()
            peak_price = sub_df['SP500_Close'].iloc[peak_idx_loc]
            peak_date = sub_df.index[peak_idx_loc]
            peak_idx = peak_idx_loc
            
        # 상승 국면 통계
        up_duration_weeks = int((peak_date - end_date).days / 7)
        up_return = (peak_price / start_price - 1) * 100
        
        # 하락 국면 추적 (Peak 이후부터 다음 최저점 Trough 탐색)
        # Peak 이후 10% 이상 하락을 유발한 Trough를 찾거나, 반등하여 전고점을 돌파하기 전까지의 최저점
        post_peak_df = sub_df.iloc[peak_idx:]
        if len(post_peak_df) > 1:
            trough_price = peak_price
            trough_date = peak_date
            trough_idx = 0
            
            for j in range(len(post_peak_df)):
                curr_p = post_peak_df['SP500_Close'].iloc[j]
                curr_d = post_peak_df.index[j]
                
                if curr_p < trough_price:
                    trough_price = curr_p
                    trough_date = curr_d
                    trough_idx = j
                
                # 만약 바닥을 찍고 다시 전고점(Peak)을 돌파했다면 하락 국면 종료로 간주
                if curr_p >= peak_price and j > trough_idx:
                    break
            
            down_duration_weeks = int((trough_date - peak_date).days / 7)
            down_drop = (trough_price / peak_price - 1) * 100
        else:
            down_duration_weeks = 0
            down_drop = 0.0
            trough_date = peak_date
            
        results.append({
            'name': name,
            'end_date': end_date.strftime('%Y-%m-%d'),
            'peak_date': peak_date.strftime('%Y-%m-%d'),
            'trough_date': trough_date.strftime('%Y-%m-%d'),
            'up_weeks': up_duration_weeks,
            'up_ret': up_return,
            'down_weeks': down_duration_weeks,
            'down_drop': down_drop
        })
        
        print(f"▶ [{name}] 요동종료일: {end_date.strftime('%Y-%m-%d')}")
        print(f"  - 상승 추세: {up_duration_weeks}주 지속 | 상승폭: +{up_return:.2f}% (정점일: {peak_date.strftime('%Y-%m-%d')})")
        print(f"  - 차기 하락: {down_duration_weeks}주 지속 | 하락폭: {down_drop:.2f}% (최저점: {trough_date.strftime('%Y-%m-%d')})")
        print("-" * 75)
        
    df_res = pd.DataFrame(results)
    
    print("\n=========================================================================")
    print(" 종합 평균 통계 (Average Statistics)")
    print("=========================================================================")
    print(f"평균 상승 추세 지속 기간: {df_res['up_weeks'].mean():.1f} 주 (약 {df_res['up_weeks'].mean()/4.3:.1f}개월)")
    print(f"평균 상승폭: +{df_res['up_ret'].mean():.2f}%")
    print(f"평균 차기 하락 지속 기간: {df_res['down_weeks'].mean():.1f} 주 (약 {df_res['down_weeks'].mean()/4.3:.1f}개월)")
    print(f"평균 차기 하락폭: {df_res['down_drop'].mean():.2f}%")
    print("=========================================================================")

if __name__ == '__main__':
    main()
