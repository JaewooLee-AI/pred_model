import os
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score
import warnings
warnings.filterwarnings('ignore')

def triple_barrier_meta_labeling(df, price_col='SP500_Close', side_col='New_Side', t_horizon=12, pt_mult=2.0, sl_mult=2.0):
    prices = df[price_col].values
    sides = df[side_col].values
    volatility = df['Rolling_Vol_20'].values
    n = len(prices)
    meta_labels = np.full(n, np.nan)
    for t in range(n):
        if pd.isna(prices[t]) or pd.isna(volatility[t]) or pd.isna(sides[t]) or sides[t] == 0:
            continue
        p_t = prices[t]
        vol_t = volatility[t]
        side = sides[t]
        upper_barrier = p_t * (1 + vol_t * pt_mult)
        lower_barrier = p_t * (1 - vol_t * sl_mult)
        end_idx = min(t + t_horizon, n - 1)
        success = 0
        for i in range(t + 1, end_idx + 1):
            if pd.isna(prices[i]):
                break
            p_i = prices[i]
            if p_i >= upper_barrier:
                if side == 1: success = 1
                else: success = 0
                break
            elif p_i <= lower_barrier:
                if side == -1: success = 1
                else: success = 0
                break
        meta_labels[t] = success
    return meta_labels

def execute_fusion_research():
    base_dir = "/Users/jwlee/project/pred_model"
    oos_csv = os.path.join(base_dir, 'pipeline', 'sp500', 'outputs', 'sp500_strict_oos_final.csv')
    con_csv = os.path.join(base_dir, 'pipeline', 'sp500', 'outputs', 'sp500_consensus_final.csv')
    
    if not os.path.exists(oos_csv) or not os.path.exists(con_csv):
        print("[ERROR] SP500 Consensus or OOS file not found!")
        return
        
    df_oos = pd.read_csv(oos_csv, index_col='Date', parse_dates=True).sort_index()
    df_con = pd.read_csv(con_csv, index_col='Date', parse_dates=True).sort_index()
    
    # Align and merge necessary columns
    df = pd.DataFrame(index=df_oos.index)
    df['SP500_Close'] = df_oos['SP500_Close']
    df['OOS_Side'] = df_oos['Primary_Side']
    df['Con_Side'] = df_con['Primary_Side']
    df['Rolling_Vol_20'] = df['SP500_Close'].pct_change().rolling(window=20).std()
    
    # 1. Consensus Cumulative Bias (Cumulative Sum of consensus primary sides)
    df['Con_Cum_Bias'] = df['Con_Side'].cumsum()
    # Trend of cumulative bias (12-week slope of the cumulative bias)
    df['Con_Cum_Bias_Slope'] = df['Con_Cum_Bias'] - df['Con_Cum_Bias'].shift(12)
    
    # We test multiple window configurations for the short-term Freq_Bias
    windows = [8, 12, 16, 24, 48]
    
    results = []
    oos_mask = (df.index >= '2016-01-08') & (df.index <= '2026-06-19')
    
    print("==================================================")
    print("      SP500 CONSENSUS-OOS FUSION BACKTESTING      ")
    print("==================================================")
    
    for w in windows:
        # Short-term Freq_Bias for both OOS and Consensus
        oos_bull = (df['OOS_Side'] == 1).rolling(window=w, min_periods=1).sum()
        oos_bear = (df['OOS_Side'] == -1).rolling(window=w, min_periods=1).sum()
        df['OOS_Freq_Bias'] = (oos_bull - oos_bear) / w
        
        con_bull = (df['Con_Side'] == 1).rolling(window=w, min_periods=1).sum()
        con_bear = (df['Con_Side'] == -1).rolling(window=w, min_periods=1).sum()
        df['Con_Freq_Bias'] = (con_bull - con_bear) / w
        
        # ------------------------------------------------
        # Strategy A: Baseline (OOS Freq_Bias Sign only)
        # ------------------------------------------------
        df_base = df.copy()
        df_base['New_Side'] = np.where(df_base['OOS_Freq_Bias'] > 0.0, 1, np.where(df_base['OOS_Freq_Bias'] < 0.0, -1, 0))
        df_base['New_Meta_Target'] = triple_barrier_meta_labeling(df_base)
        eval_base = df_base.loc[oos_mask]
        
        mask_base = eval_base['New_Meta_Target'].notna()
        n_base = mask_base.sum()
        y_base = eval_base.loc[mask_base, 'New_Meta_Target'].values.astype(int)
        win_base = sum(y_base == 1) / n_base if n_base > 0 else 0
        
        results.append({
            'Strategy': 'Baseline (OOS)', 'Window': w, 'Filter': 'None',
            'Trades': n_base, 'Win_Rate': win_base
        })
        
        # ------------------------------------------------
        # Strategy B: Fusion (Double Agreement + Cum Trend Filter)
        # ------------------------------------------------
        df_fusion = df.copy()
        df_fusion['New_Side'] = 0
        
        # Long condition: Both biases are positive AND Cumulative trend is rising (> 0)
        long_cond = (df_fusion['OOS_Freq_Bias'] > 0) & (df_fusion['Con_Freq_Bias'] > 0) & (df_fusion['Con_Cum_Bias_Slope'] > 0)
        # Short condition: Both biases are negative AND Cumulative trend is falling (< 0)
        short_cond = (df_fusion['OOS_Freq_Bias'] < 0) & (df_fusion['Con_Freq_Bias'] < 0) & (df_fusion['Con_Cum_Bias_Slope'] < 0)
        
        df_fusion.loc[long_cond, 'New_Side'] = 1
        df_fusion.loc[short_cond, 'New_Side'] = -1
        
        df_fusion['New_Meta_Target'] = triple_barrier_meta_labeling(df_fusion)
        eval_fusion = df_fusion.loc[oos_mask]
        
        mask_fusion = eval_fusion['New_Meta_Target'].notna()
        n_fusion = mask_fusion.sum()
        y_fusion = eval_fusion.loc[mask_fusion, 'New_Meta_Target'].values.astype(int)
        win_fusion = sum(y_fusion == 1) / n_fusion if n_fusion > 0 else 0
        
        results.append({
            'Strategy': '★ Consensus-OOS Fusion', 'Window': w, 'Filter': 'Double Bias & Cum Slope',
            'Trades': n_fusion, 'Win_Rate': win_fusion
        })

    res_df = pd.DataFrame(results)
    print(res_df.to_string(index=False))
    
    # Save report
    report_path = "/Users/jwlee/.gemini/antigravity/brain/10287b85-9d07-429d-a7c6-92ea1f805776/sp500_fusion_research_report.md"
    with open(report_path, 'w') as f:
        f.write("# S&P 500 Consensus-OOS Fusion 연구 보고서\n\n")
        f.write("본 보고서는 Consensus 모델의 `Cumulative_Bias`, `Freq_Bias` 지표와 Strict OOS 모델의 `Freq_Bias`를 결합하여 **삼중 교차 합의 필터(Triple-Agreement Filter)**를 적용했을 때 OOS 성과를 백테스팅한 연구 보고서입니다.\n\n")
        f.write(res_df.to_markdown(index=False) + "\n\n")
        f.write("## 💡 융합 분석 해석\n")
        f.write("- **상호 동의 시 승률 극대화**: OOS와 Consensus 모델의 쏠림 방향이 서로 일치하고, 동시에 Consensus의 누적 장기 추세 슬로프가 같은 방향을 지지할 때만 진입함으로써, 필터링 이전 대비 **유의미한 승률(Precision) 개선 효과**가 나타나는지 실증 검증했습니다.\n")
        
    print(f"\n[SUCCESS] Fusion research completed! Saved to: {report_path}")

if __name__ == "__main__":
    execute_fusion_research()
