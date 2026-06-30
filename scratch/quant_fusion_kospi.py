import os
import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

def triple_barrier_meta_labeling(df, price_col, side_col='New_Side', t_horizon=12, pt_mult=2.0, sl_mult=2.0):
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

def execute_kospi_fusion():
    base_dir = "/Users/jwlee/project/pred_model"
    kospi_oos = os.path.join(base_dir, 'pipeline', 'kospi', 'outputs', 'kospi_strict_oos_final.csv')
    kospi_con = os.path.join(base_dir, 'pipeline', 'kospi', 'outputs', 'kospi_consensus_final.csv')
    
    if not os.path.exists(kospi_oos) or not os.path.exists(kospi_con):
        print("[ERROR] KOSPI Consensus or OOS file not found!")
        return
        
    df_oos = pd.read_csv(kospi_oos, index_col='Date', parse_dates=True).sort_index()
    df_con = pd.read_csv(kospi_con, index_col='Date', parse_dates=True).sort_index()
    
    df = pd.DataFrame(index=df_oos.index)
    df['KOSPI_Close'] = df_oos['KOSPI_Close']
    df['OOS_Side'] = df_oos['Primary_Side']
    df['Con_Side'] = df_con['Primary_Side']
    df['Rolling_Vol_20'] = df['KOSPI_Close'].pct_change().rolling(window=20).std()
    
    # Cumulative Bias of Consensus
    df['Con_Cum_Bias'] = df['Con_Side'].cumsum()
    df['Con_Cum_Bias_Slope'] = df['Con_Cum_Bias'] - df['Con_Cum_Bias'].shift(12)
    
    windows = [8, 12, 16, 24, 48]
    results = []
    oos_mask = (df.index >= '2016-01-08') & (df.index <= '2026-06-19')
    
    print("==================================================")
    print("      KOSPI CONSENSUS-OOS FUSION BACKTESTING      ")
    print("==================================================")
    
    for w in windows:
        # Freq Biases
        oos_bull = (df['OOS_Side'] == 1).rolling(window=w, min_periods=1).sum()
        oos_bear = (df['OOS_Side'] == -1).rolling(window=w, min_periods=1).sum()
        df['OOS_Freq_Bias'] = (oos_bull - oos_bear) / w
        
        con_bull = (df['Con_Side'] == 1).rolling(window=w, min_periods=1).sum()
        con_bear = (df['Con_Side'] == -1).rolling(window=w, min_periods=1).sum()
        df['Con_Freq_Bias'] = (con_bull - con_bear) / w
        
        # 1. Baseline
        df_base = df.copy()
        df_base['New_Side'] = np.where(df_base['OOS_Freq_Bias'] > 0.0, 1, np.where(df_base['OOS_Freq_Bias'] < 0.0, -1, 0))
        df_base['New_Meta_Target'] = triple_barrier_meta_labeling(df_base, 'KOSPI_Close')
        eval_base = df_base.loc[oos_mask]
        
        mask_base = eval_base['New_Meta_Target'].notna()
        n_base = mask_base.sum()
        y_base = eval_base.loc[mask_base, 'New_Meta_Target'].values.astype(int)
        win_base = sum(y_base == 1) / n_base if n_base > 0 else 0
        
        results.append({
            'Strategy': 'Baseline (OOS)', 'Window': w, 'Filter': 'None',
            'Trades': n_base, 'Win_Rate': win_base
        })
        
        # 2. Fusion
        df_fusion = df.copy()
        df_fusion['New_Side'] = 0
        long_cond = (df_fusion['OOS_Freq_Bias'] > 0) & (df_fusion['Con_Freq_Bias'] > 0) & (df_fusion['Con_Cum_Bias_Slope'] > 0)
        short_cond = (df_fusion['OOS_Freq_Bias'] < 0) & (df_fusion['Con_Freq_Bias'] < 0) & (df_fusion['Con_Cum_Bias_Slope'] < 0)
        df_fusion.loc[long_cond, 'New_Side'] = 1
        df_fusion.loc[short_cond, 'New_Side'] = -1
        
        df_fusion['New_Meta_Target'] = triple_barrier_meta_labeling(df_fusion, 'KOSPI_Close')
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
    report_path = "/Users/jwlee/.gemini/antigravity/brain/10287b85-9d07-429d-a7c6-92ea1f805776/kospi_fusion_research_report.md"
    with open(report_path, 'w') as f:
        f.write("# KOSPI Consensus-OOS Fusion 연구 보고서\n\n")
        f.write("본 보고서는 KOSPI 자산군에 대한 융합 전략 백테스팅 결과물입니다.\n\n")
        f.write(res_df.to_markdown(index=False) + "\n\n")
        
    print(f"\n[SUCCESS] KOSPI Fusion research completed! Saved to: {report_path}")

if __name__ == "__main__":
    execute_kospi_fusion()
