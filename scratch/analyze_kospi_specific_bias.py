import pandas as pd
import numpy as np
import json
from scipy.stats import pearsonr

def main():
    csv_path = "/Users/jwlee/project/pred_model/pipeline/kospi/outputs/kospi_consensus_final.csv"
    df = pd.read_csv(csv_path)
    df['Date'] = pd.to_datetime(df['Date'])
    
    # 1. 사용자 캡처본 설정 반영: 임계값 0.43, 바이어스 윈도우 6주
    threshold = 0.43
    bias_window = 6
    
    df['Custom_Signal'] = np.where(df['Meta_Probability'] >= threshold, df['Primary_Side'], 0)
    df['Signal_Energy'] = df['Custom_Signal'] * df['Meta_Probability']
    df['Cumulative_Bias'] = df['Signal_Energy'].rolling(window=bias_window, min_periods=1).sum()
    
    # 2. 쿼리 구간 추출: 2026-12-04 ~ 2027-03-26
    start_query_date = pd.to_datetime("2026-12-04")
    end_query_date = pd.to_datetime("2027-03-26")
    
    query_df = df[(df['Date'] >= start_query_date) & (df['Date'] <= end_query_date)].copy()
    query_bias = query_df['Cumulative_Bias'].values
    window_size = len(query_df)
    
    print(f"Query Period: {start_query_date.strftime('%Y-%m-%d')} ~ {end_query_date.strftime('%Y-%m-%d')} ({window_size} weeks)")
    print(f"Query Bias values: {query_bias.tolist()}")
    
    # Close가 존재하는 역사적 구간 분할
    hist_end_idx = df[df['KOSPI_Close'].isna()].index.min()
    hist_df = df.iloc[:hist_end_idx].copy()
    
    # 3. 슬라이딩 윈도우 탐색
    results = []
    for i in range(len(hist_df) - window_size + 1):
        sub_hist = hist_df.iloc[i : i + window_size]
        hist_bias = sub_hist['Cumulative_Bias'].values
        
        if np.std(query_bias) == 0 or np.std(hist_bias) == 0:
            if np.all(query_bias == 0) and np.all(hist_bias == 0):
                corr = 1.0
            else:
                corr = 0.0
        else:
            corr, _ = pearsonr(query_bias, hist_bias)
            
        dist = np.sqrt(np.sum((query_bias - hist_bias) ** 2))
        
        results.append({
            'start_idx': i,
            'end_idx': i + window_size - 1,
            'start_date': sub_hist['Date'].iloc[0],
            'end_date': sub_hist['Date'].iloc[-1],
            'corr': corr,
            'dist': dist
        })
        
    results_df = pd.DataFrame(results)
    results_df = results_df.dropna(subset=['corr'])
    
    # 0.5 이상의 상관관계를 가지는 구간 중 유클리드 거리가 가장 가까운 독립 구간 탐색
    sorted_results = results_df.sort_values(by='dist', ascending=True)
    
    top_matches = []
    selected_ranges = []
    
    for idx, row in sorted_results.iterrows():
        start_date = row['start_date']
        end_date = row['end_date']
        
        # 50% 이상 중첩되는 구간 방지
        overlap = False
        for s_r in selected_ranges:
            latest_start = max(start_date, s_r[0])
            earliest_end = min(end_date, s_r[1])
            intersection = (earliest_end - latest_start).days
            if intersection > 0:
                total_span = (end_date - start_date).days
                if intersection / total_span > 0.5:
                    overlap = True
                    break
        if overlap:
            continue
            
        selected_ranges.append((start_date, end_date))
        
        # 이후 6개월(26주), 10개월(43주), 12개월(52주) 수익률 조사
        end_idx = int(row['end_idx'])
        base_price = df['KOSPI_Close'].iloc[end_idx]
        
        # 미래 데이터 바운더리 체크
        ret_6m = np.nan
        ret_10m = np.nan
        ret_12m = np.nan
        
        if end_idx + 26 < hist_end_idx:
            ret_6m = (df['KOSPI_Close'].iloc[end_idx + 26] - base_price) / base_price
        if end_idx + 43 < hist_end_idx:
            ret_10m = (df['KOSPI_Close'].iloc[end_idx + 43] - base_price) / base_price
        if end_idx + 52 < hist_end_idx:
            ret_12m = (df['KOSPI_Close'].iloc[end_idx + 52] - base_price) / base_price
            
        top_matches.append({
            'rank': len(top_matches) + 1,
            'start_date': start_date.strftime('%Y-%m-%d'),
            'end_date': end_date.strftime('%Y-%m-%d'),
            'corr': row['corr'],
            'dist': row['dist'],
            'end_price': float(base_price),
            'ret_6m': float(ret_6m) if not np.isnan(ret_6m) else None,
            'ret_10m': float(ret_10m) if not np.isnan(ret_10m) else None,
            'ret_12m': float(ret_12m) if not np.isnan(ret_12m) else None,
        })
        
        if len(top_matches) >= 3:
            break
            
    # 결과를 JSON 파일로 임시 저장하고 터미널에 프린트
    print("\n--- TOP MATCHES ---")
    for m in top_matches:
        print(f"Rank {m['rank']}: {m['start_date']} ~ {m['end_date']} (Corr: {m['corr']:.4f}, Dist: {m['dist']:.4f})")
        print(f"  -> 6M Return: {m['ret_6m']:.2%} | 10M Return: {m['ret_10m']:.2%} | 12M Return: {m['ret_12m']:.2%}" if m['ret_6m'] is not None else "  -> Future returns not fully available.")
        
    with open("scratch/specific_bias_matches.json", "w") as f:
        json.dump(top_matches, f, indent=4)

if __name__ == "__main__":
    main()
