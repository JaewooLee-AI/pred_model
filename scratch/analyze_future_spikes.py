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
    
    # 2026-06-18 기준선으로 과거/미래 분할
    future_start = '2026-06-18'
    df_hist = df[df.index <= future_start].copy()
    df_fut = df[df.index > future_start].copy()
    
    print("==================================================")
    print(" 1. 2026년 미래 구간 예측 상세 모니터링")
    print("==================================================")
    for date, row in df_fut.iterrows():
        print(f"날짜: {date.strftime('%Y-%m-%d')} | Predicted_Close: {row['Predicted_Close']:.1f} | "
              f"Primary_Side: {row['Primary_Side']:.0f} | MetaProb: {row['Meta_Probability']:.4f} | "
              f"Final_Signal: {row['Final_Signal']:.0f}")
              
    # 스파이크 임계값 재확인
    q90 = df_hist['Meta_Probability'].quantile(0.90)
    q10 = df_hist['Meta_Probability'].quantile(0.10)
    print(f"\n[스파이크 기준값] 상위 10% (상승/하락 확신): >= {q90:.4f} | 하위 10% (항복): <= {q10:.4f}")
    
    # 미래 구간에서 스파이크 횟수 세기
    fut_up_spikes = df_fut[(df_fut['Primary_Side'] == 1) & (df_fut['Meta_Probability'] >= q90)]
    fut_bear_spikes = df_fut[(df_fut['Primary_Side'] == -1) & (df_fut['Meta_Probability'] >= q90)]
    fut_low_spikes = df_fut[df_fut['Meta_Probability'] <= q10]
    
    print(f"미래 구간 내 상승(Long) 확신 스파이크: {len(fut_up_spikes)}회")
    print(f"미래 구간 내 하락(Short) 확신 스파이크: {len(fut_bear_spikes)}회")
    print(f"미래 구간 내 확신도 바닥(항복) 스파이크: {len(fut_low_spikes)}회")
    
    # ----------------------------------------------------
    # 2. 과거 역사적 구간 중 미래와 유사하게 스파이크가 짧은 주기로 반복된 구간 탐색
    # ----------------------------------------------------
    # 롤링 12주(약 3개월) 동안 메타 스파이크(상위 10% 또는 하위 10% 통틀어)가 몇 번 발생하는지 카운팅
    df_hist['Is_Spike'] = (df_hist['Meta_Probability'] >= q90) | (df_hist['Meta_Probability'] <= q10)
    df_hist['Spike_Count_12w'] = df_hist['Is_Spike'].rolling(12).sum()
    
    df_fut['Is_Spike'] = (df_fut['Meta_Probability'] >= q90) | (df_fut['Meta_Probability'] <= q10)
    fut_spike_freq = df_fut['Is_Spike'].sum()
    fut_len = len(df_fut)
    
    print("\n==================================================")
    print(" 2. 과거 역사적 구간 중 미래와 유사한 변동성 구간 탐색")
    print("==================================================")
    print(f"미래 구간 길이: {fut_len}주 동안 총 {fut_spike_freq}회의 극단적 스파이크 발생 (비율: {fut_spike_freq/fut_len*100:.1f}%)")
    
    # 과거 12주 롤링 윈도우 중 극단적 스파이크가 4회 이상 발생한 구간(즉, 12주 중 1/3 이상이 스파이크 상태)을 검색
    high_freq_hist = df_hist[df_hist['Spike_Count_12w'] >= 5]
    print(f"과거 역사적 구간 중 스파이크 고빈도 발생 주간 수: {len(high_freq_hist)}주")
    
    # 연속된 고빈도 구간을 묶어서 출력
    if len(high_freq_hist) > 0:
        clusters = []
        current_cluster = [high_freq_hist.index[0]]
        for i in range(1, len(high_freq_hist)):
            diff = (high_freq_hist.index[i] - high_freq_hist.index[i-1]).days
            if diff <= 14: # 2주 이내면 같은 구간으로 묶음
                current_cluster.append(high_freq_hist.index[i])
            else:
                clusters.append(current_cluster)
                current_cluster = [high_freq_hist.index[i]]
        clusters.append(current_cluster)
        
        print("\n[과거 메타 확률 스파이크 요동(혼조/변곡) 구간 리스트]")
        for c in clusters:
            start_date = c[0] - pd.Timedelta(weeks=12) # 롤링 시작 시점으로 역산
            end_date = c[-1]
            sub_df = df_hist.loc[start_date:end_date]
            
            # 해당 구간 동안의 주가 변화율 및 특징
            ret = (sub_df['SP500_Close'].iloc[-1] / sub_df['SP500_Close'].iloc[0] - 1) * 100
            min_close = sub_df['SP500_Close'].min()
            max_close = sub_df['SP500_Close'].max()
            dd = (min_close / max_close - 1) * 100
            
            print(f"● 기간: {start_date.strftime('%Y-%m-%d')} ~ {end_date.strftime('%Y-%m-%d')} (약 {len(sub_df)}주)")
            print(f"  - S&P500 등락률: {ret:.2f}% | 최대 낙폭(Drawdown): {dd:.2f}%")
            print(f"  - 스파이크 발생 종류: 상승확신 {len(sub_df[(sub_df['Primary_Side'] == 1) & (sub_df['Meta_Probability'] >= q90)])}회 | "
                  f"하락확신 {len(sub_df[(sub_df['Primary_Side'] == -1) & (sub_df['Meta_Probability'] >= q90)])}회 | "
                  f"항복(바닥) {len(sub_df[sub_df['Meta_Probability'] <= q10])}회")
            print("-" * 50)

if __name__ == '__main__':
    main()
