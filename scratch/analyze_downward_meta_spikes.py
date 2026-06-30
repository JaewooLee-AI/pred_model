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
    df_hist = df[df['SP500_Close'].notna()].copy()
    
    # 미래 수익률 정의
    for w in [1, 2, 4, 8, 12]:
        df_hist[f'Fwd_Ret_{w}w'] = df_hist['SP500_Close'].shift(-w) / df_hist['SP500_Close'] - 1
        
    # KAMA를 이용한 추세 정의
    df_hist['Trend_KAMA'] = np.where(df_hist['SP500_Close'] > df_hist['KAMA_10'], 'Up', 'Down')
    
    # ----------------------------------------------------
    # 분석 케이스 1: 1차 예측이 하락(Primary_Side == -1)이면서 Meta_Probability가 높게 치솟은 경우
    # (즉, "하락할 확률이 매우 높다"는 모델의 숏 확신 신호)
    # ----------------------------------------------------
    
    # Meta_Probability의 90% 분위수
    q90_prob = df_hist['Meta_Probability'].quantile(0.90)
    
    # "하락 확신 스파이크" 정의
    df_hist['Bearish_Spike'] = (df_hist['Primary_Side'] == -1) & (df_hist['Meta_Probability'] >= q90_prob)
    bear_spikes = df_hist[df_hist['Bearish_Spike'] == True]
    bear_non_spikes = df_hist[df_hist['Bearish_Spike'] == False]
    
    print("=================================================================")
    print(" [케이스 A] 하락 예측(Primary_Side==-1) + Meta_Probability 스파이크")
    print("   (모델이 '숏(하락) 포지션이 성공할 것'이라고 강력히 확신한 구간)")
    print("=================================================================")
    print(f"총 하락 확신 스파이크 횟수: {len(bear_spikes)} 회")
    
    if len(bear_spikes) > 0:
        for w in [1, 4, 8, 12]:
            spike_ret = bear_spikes[f'Fwd_Ret_{w}w'] * 100
            non_spike_ret = bear_non_spikes[f'Fwd_Ret_{w}w'] * 100
            
            t_stat, p_val = ttest_ind(spike_ret.dropna(), non_spike_ret.dropna(), equal_var=False)
            down_prob = (spike_ret < 0).mean() * 100 # 하락할 확률
            
            print(f"  {w}주 후: 스파이크 시 평균 수익률 = {spike_ret.mean():.2f}% | "
                  f"일반 시 = {non_spike_ret.mean():.2f}% | "
                  f"실제 하락 확률(성공률) = {down_prob:.1f}% | p-value = {p_val:.4f}")
            
        print("\n  >> 하락 확신 스파이크 발생 일자 및 수익률 (최근 10개):")
        for date, row in bear_spikes.tail(10).iterrows():
            print(f"    날짜: {date.strftime('%Y-%m-%d')} | Close: {row['SP500_Close']:.1f} | MetaProb: {row['Meta_Probability']:.2f} | 4w_Return: {row['Fwd_Ret_4w']*100:.2f}% | 12w_Return: {row['Fwd_Ret_12w']*100:.2f}%")
    else:
        print("하락 확신 스파이크가 발생하지 않았습니다.")
        
    print("\n" + "="*65 + "\n")
    
    # ----------------------------------------------------
    # 분석 케이스 2: Meta_Probability 값 자체가 극단적으로 낮아진 경우 (하락 하위 10% 분위수 이하)
    # (즉, "모델이 확신을 전혀 가지지 못하거나, 시장이 극단적으로 혼조세를 보이는 구간")
    # ----------------------------------------------------
    
    q10_prob = df_hist['Meta_Probability'].quantile(0.10)
    df_hist['Meta_Low_Spike'] = df_hist['Meta_Probability'] <= q10_prob
    low_spikes = df_hist[df_hist['Meta_Low_Spike'] == True]
    low_non_spikes = df_hist[df_hist['Meta_Low_Spike'] == False]
    
    print("=================================================================")
    print(" [케이스 B] Meta_Probability 자체의 극단적 하락 스파이크 (하위 10% 이하)")
    print("   (모델의 확신도가 바닥을 쳐서 '잘 모르겠다'의 극단에 다다른 구간)")
    print("=================================================================")
    print(f"Meta_Probability 10% 분위수: {q10_prob:.4f}")
    print(f"총 메타 확률 하락 스파이크 횟수: {len(low_spikes)} 회")
    
    # 이 구간이 상승 추세인지 하락 추세인지에 따라 구분해서 분석
    # Case B-1: 상승 추세 중 Meta_Probability가 극단적으로 낮은 경우 (추세 붕괴 직전의 불안 신호인가?)
    up_low_spikes = low_spikes[low_spikes['Trend_KAMA'] == 'Up']
    up_low_non_spikes = low_non_spikes[low_non_spikes['Trend_KAMA'] == 'Up']
    
    print(f"\n >>> [B-1] 상승 추세 중 Meta_Probability 바닥 횟수: {len(up_low_spikes)}")
    if len(up_low_spikes) > 0:
        for w in [1, 4, 8, 12]:
            spike_ret = up_low_spikes[f'Fwd_Ret_{w}w'] * 100
            non_spike_ret = up_low_non_spikes[f'Fwd_Ret_{w}w'] * 100
            
            t_stat, p_val = ttest_ind(spike_ret.dropna(), non_spike_ret.dropna(), equal_var=False)
            down_prob = (spike_ret < 0).mean() * 100 # 하락할 확률
            
            print(f"  {w}주 후: 스파이크 시 평균 수익률 = {spike_ret.mean():.2f}% | "
                  f"일반 시 = {non_spike_ret.mean():.2f}% | "
                  f"하락 확률 = {down_prob:.1f}% | p-value = {p_val:.4f}")
                  
        print("\n  >> 상승 추세 중 Meta_Probability 바닥 발생 일자 (최근 5개):")
        for date, row in up_low_spikes.tail(5).iterrows():
            print(f"    날짜: {date.strftime('%Y-%m-%d')} | Close: {row['SP500_Close']:.1f} | MetaProb: {row['Meta_Probability']:.2f} | 4w_Return: {row['Fwd_Ret_4w']*100:.2f}% | 12w_Return: {row['Fwd_Ret_12w']*100:.2f}%")

    # Case B-2: 하락 추세 중 Meta_Probability가 극단적으로 낮은 경우
    down_low_spikes = low_spikes[low_spikes['Trend_KAMA'] == 'Down']
    down_low_non_spikes = low_non_spikes[low_non_spikes['Trend_KAMA'] == 'Down']
    
    print(f"\n >>> [B-2] 하락 추세 중 Meta_Probability 바닥 횟수: {len(down_low_spikes)}")
    if len(down_low_spikes) > 0:
        for w in [1, 4, 8, 12]:
            spike_ret = down_low_spikes[f'Fwd_Ret_{w}w'] * 100
            non_spike_ret = down_low_non_spikes[f'Fwd_Ret_{w}w'] * 100
            
            t_stat, p_val = ttest_ind(spike_ret.dropna(), non_spike_ret.dropna(), equal_var=False)
            up_prob = (spike_ret > 0).mean() * 100 # 상승할 확률
            
            print(f"  {w}주 후: 스파이크 시 평균 수익률 = {spike_ret.mean():.2f}% | "
                  f"일반 시 = {non_spike_ret.mean():.2f}% | "
                  f"상승 확률 = {up_prob:.1f}% | p-value = {p_val:.4f}")
                  
        print("\n  >> 하락 추세 중 Meta_Probability 바닥 발생 일자 (최근 5개):")
        for date, row in down_low_spikes.tail(5).iterrows():
            print(f"    날짜: {date.strftime('%Y-%m-%d')} | Close: {row['SP500_Close']:.1f} | MetaProb: {row['Meta_Probability']:.2f} | 4w_Return: {row['Fwd_Ret_4w']*100:.2f}% | 12w_Return: {row['Fwd_Ret_12w']*100:.2f}%")
            
    print("=================================================================")

if __name__ == '__main__':
    main()
