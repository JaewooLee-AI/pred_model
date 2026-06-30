import os
import pandas as pd
import numpy as np
from scipy.stats import ttest_ind

def main():
    base_dir = "/Users/jwlee/project/pred_model"
    data_path = os.path.join(base_dir, "pipeline", "sp500", "outputs", "sp500_consensus_final.csv")
    
    if not os.path.exists(data_path):
        print(f"Data file not found at {data_path}")
        return
        
    df = pd.read_csv(data_path, index_col='Date', parse_dates=True).sort_index()
    
    # 역사적 구간만 사용 (미래 예측 구간은 실제 SP500_Close가 없으므로 제외)
    df_hist = df[df['SP500_Close'].notna()].copy()
    
    # 1. 미래 수익률 정의 (1주, 2주, 4주, 8주, 12주)
    for w in [1, 2, 4, 8, 12]:
        df_hist[f'Fwd_Ret_{w}w'] = df_hist['SP500_Close'].shift(-w) / df_hist['SP500_Close'] - 1
        
    # 2. Meta_Probability 스파이크 정의
    # 절대 임계값 및 상위 백분위수 활용
    # Meta_Probability의 rolling 20주 z-score 정의
    roll_mean = df_hist['Meta_Probability'].rolling(20).mean()
    roll_std = df_hist['Meta_Probability'].rolling(20).std()
    df_hist['Meta_Prob_Z'] = (df_hist['Meta_Probability'] - roll_mean) / (roll_std + 1e-8)
    
    # 다양한 스파이크 기준 정의
    # 기준 1: 절대 확률이 0.75 이상
    df_hist['Spike_Abs_0.75'] = df_hist['Meta_Probability'] >= 0.75
    # 기준 2: Rolling Z-Score가 2.0 이상
    df_hist['Spike_Z_2.0'] = df_hist['Meta_Prob_Z'] >= 2.0
    # 기준 3: 상위 10% 값
    q90 = df_hist['Meta_Probability'].quantile(0.90)
    df_hist['Spike_Quant_90'] = df_hist['Meta_Probability'] >= q90
    
    # 3. 현재 추세 정의
    # 추세 기준 A: SP500_Close > KAMA_10 (가격이 적응형 이평선 위에 있는가)
    df_hist['Trend_KAMA'] = np.where(df_hist['SP500_Close'] > df_hist['KAMA_10'], 'Up', 'Down')
    # 추세 기준 B: Primary_Side (1차 모델 예측 방향)
    df_hist['Trend_Primary'] = np.where(df_hist['Primary_Side'] == 1, 'Up', 'Down')
    # 추세 기준 C: 4주 가격 모멘텀
    df_hist['Trend_Momentum_4w'] = np.where(df_hist['SP500_Close'] > df_hist['SP500_Close'].shift(4), 'Up', 'Down')
    
    print(f"총 분석 데이터 수: {len(df_hist)} 주")
    print(f"Meta_Probability 90% 분위수: {q90:.4f}")
    print("--------------------------------------------------")
    
    def run_analysis(spike_col, trend_col):
        print(f"\n[분석 조합] 스파이크 기준: {spike_col} | 추세 기준: {trend_col}")
        
        # 전체 평균 수익률 (비교용)
        for w in [1, 4, 8, 12]:
            overall_avg = df_hist[f'Fwd_Ret_{w}w'].mean() * 100
            print(f"전체 평균 {w}주 후 수익률: {overall_avg:.2f}%")
            
        spikes = df_hist[df_hist[spike_col] == True]
        non_spikes = df_hist[df_hist[spike_col] == False]
        
        # Case 1: 상승 추세 (Up)에서의 스파이크 -> 꼭지 및 하락 반전 가설
        up_spikes = spikes[spikes[trend_col] == 'Up']
        up_non_spikes = non_spikes[non_spikes[trend_col] == 'Up']
        
        print(f"\n >>> 상승 추세 중 스파이크 횟수: {len(up_spikes)}")
        if len(up_spikes) > 0:
            for w in [1, 4, 8, 12]:
                spike_ret = up_spikes[f'Fwd_Ret_{w}w'] * 100
                non_spike_ret = up_non_spikes[f'Fwd_Ret_{w}w'] * 100
                
                t_stat, p_val = ttest_ind(spike_ret.dropna(), non_spike_ret.dropna(), equal_var=False)
                win_rate = (spike_ret < 0).mean() * 100  # 하락할 확률
                
                print(f"  {w}주 후: 스파이크 시 평균 수익률 = {spike_ret.mean():.2f}% | "
                      f"일반 시 = {non_spike_ret.mean():.2f}% | "
                      f"하락 확률 = {win_rate:.1f}% | p-value = {p_val:.4f}")
                
        # Case 2: 하락 추세 (Down)에서의 스파이크 -> 바닥 및 상승 반전 가설
        down_spikes = spikes[spikes[trend_col] == 'Down']
        down_non_spikes = non_spikes[non_spikes[trend_col] == 'Down']
        
        print(f"\n >>> 하락 추세 중 스파이크 횟수: {len(down_spikes)}")
        if len(down_spikes) > 0:
            for w in [1, 4, 8, 12]:
                spike_ret = down_spikes[f'Fwd_Ret_{w}w'] * 100
                non_spike_ret = down_non_spikes[f'Fwd_Ret_{w}w'] * 100
                
                t_stat, p_val = ttest_ind(spike_ret.dropna(), non_spike_ret.dropna(), equal_var=False)
                win_rate = (spike_ret > 0).mean() * 100  # 상승할 확률
                
                print(f"  {w}주 후: 스파이크 시 평균 수익률 = {spike_ret.mean():.2f}% | "
                      f"일반 시 = {non_spike_ret.mean():.2f}% | "
                      f"상승 확률 = {win_rate:.1f}% | p-value = {p_val:.4f}")
        print("="*60)
        
    # 세 가지 다른 조합에 대한 분석 수행
    run_analysis('Spike_Abs_0.75', 'Trend_KAMA')
    run_analysis('Spike_Quant_90', 'Trend_KAMA')
    run_analysis('Spike_Z_2.0', 'Trend_KAMA')
    
    # 4. 차트로 확인하기 위해 스파이크 지점의 상세 리스트 출력
    # Z-Score 기준 상승 추세 꼭지와 하락 추세 바닥의 사례 10개 출력
    print("\n[상승 추세 중 Meta Prob 스파이크 발생 일자 및 수익률 (꼭지 의심 지점)]")
    up_spikes_sample = df_hist[(df_hist['Spike_Z_2.0'] == True) & (df_hist['Trend_KAMA'] == 'Up')].tail(10)
    for date, row in up_spikes_sample.iterrows():
        print(f"날짜: {date.strftime('%Y-%m-%d')} | Close: {row['SP500_Close']:.1f} | MetaProb: {row['Meta_Probability']:.2f} | 4w_Return: {row['Fwd_Ret_4w']*100:.2f}% | 12w_Return: {row['Fwd_Ret_12w']*100:.2f}%")

    print("\n[하락 추세 중 Meta Prob 스파이크 발생 일자 및 수익률 (바닥 의심 지점)]")
    down_spikes_sample = df_hist[(df_hist['Spike_Z_2.0'] == True) & (df_hist['Trend_KAMA'] == 'Down')].tail(10)
    for date, row in down_spikes_sample.iterrows():
        print(f"날짜: {date.strftime('%Y-%m-%d')} | Close: {row['SP500_Close']:.1f} | MetaProb: {row['Meta_Probability']:.2f} | 4w_Return: {row['Fwd_Ret_4w']*100:.2f}% | 12w_Return: {row['Fwd_Ret_12w']*100:.2f}%")

if __name__ == '__main__':
    main()
