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
    
    # 3대 매크로 구간 정의
    phases = [
        ("코로나 유동성 랠리 (2020-04 ~ 2021-12)", "2020-04-01", "2021-12-31"),
        ("2022년 베어마켓 & 바닥 다지기 (2022-01 ~ 2023-03)", "2022-01-01", "2023-03-31"),
        ("2023년 이후 장기 대세 상승장 (2023-04 ~ 2026-06)", "2023-04-01", "2026-06-18")
    ]
    
    # 스파이크 임계값
    q90 = df_hist['Meta_Probability'].quantile(0.90)
    q10 = df_hist['Meta_Probability'].quantile(0.10)
    
    for name, start_str, end_str in phases:
        sub_df = df_hist.loc[start_str:end_str]
        
        # 성과 및 지표 요약
        start_price = sub_df['SP500_Close'].iloc[0]
        end_price = sub_df['SP500_Close'].iloc[-1]
        ret = (end_price / start_price - 1) * 100
        
        avg_meta = sub_df['Meta_Probability'].mean()
        long_pct = (sub_df['Final_Signal'] == 1).mean() * 100
        short_pct = (sub_df['Final_Signal'] == -1).mean() * 100
        neutral_pct = (sub_df['Final_Signal'] == 0).mean() * 100
        
        avg_spread = sub_df['Spread_Consensus_24_12'].mean()
        avg_velocity = sub_df['Velocity_Consensus_F12'].mean()
        
        up_spikes = len(sub_df[(sub_df['Primary_Side'] == 1) & (sub_df['Meta_Probability'] >= q90)])
        bear_spikes = len(sub_df[(sub_df['Primary_Side'] == -1) & (sub_df['Meta_Probability'] >= q90)])
        low_spikes = len(sub_df[sub_df['Meta_Probability'] <= q10])
        
        print(f"=========================================================================")
        print(f" Phase: {name}")
        print(f"=========================================================================")
        print(f"  - S&P500 가격 추이: {start_price:.1f} ➔ {end_price:.1f} ({ret:+.2f}%)")
        print(f"  - 평균 메타 확률 (Meta_Prob): {avg_meta:.4f}")
        print(f"  - 최종 신호 비중: Long {long_pct:.1f}% | Neutral {neutral_pct:.1f}% | Short {short_pct:.1f}%")
        print(f"  - 평균 합의 스프레드 (Cons_Spread 24-12): {avg_spread:.4f}")
        print(f"  - 평균 합의 속도 (Velocity_F12): {avg_velocity:.4f}")
        print(f"  - 발생 스파이크: 상승확신 {up_spikes}회 | 하락확신 {bear_spikes}회 | 항복(바닥) {low_spikes}회")
        print("-" * 75)
        
        # 각 구간 내 특이 일자 추출
        if "코로나" in name and "랠리" in name:
            # 2020년 코로나 직후 강력 상승 시작 시점의 지표
            sample = sub_df.loc['2020-04-01':'2020-07-31']
            print("  [초기 반등 상세 샘플 (2020년 4월~7월)]")
            print(sample[['SP500_Close', 'Spread_Consensus_24_12', 'Velocity_Consensus_F12', 'Meta_Probability', 'Final_Signal']].head(5))
        elif "2022년" in name:
            # 2022년 말 바닥 형성 시점
            sample = sub_df.loc['2022-09-01':'2022-12-31']
            print("  [하락장 바닥 다지기 상세 샘플 (2022년 9월~12월)]")
            print(sample[['SP500_Close', 'Spread_Consensus_24_12', 'Velocity_Consensus_F12', 'Meta_Probability', 'Final_Signal']].tail(7))
        elif "2023년 이후" in name:
            # 2023년 대세 랠리 초입
            sample = sub_df.loc['2023-04-01':'2023-07-31']
            print("  [대세 상승장 초입 상세 샘플 (2023년 4월~7월)]")
            print(sample[['SP500_Close', 'Spread_Consensus_24_12', 'Velocity_Consensus_F12', 'Meta_Probability', 'Final_Signal']].head(7))
        print("=" * 75 + "\n")

if __name__ == '__main__':
    main()
