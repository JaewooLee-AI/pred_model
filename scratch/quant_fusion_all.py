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

def run_asset_fusion(asset, price_col, oos_file, con_file, oos_start='2016-01-08', oos_end='2026-06-21'):
    df_oos = pd.read_csv(oos_file, index_col='Date', parse_dates=True).sort_index()
    df_con = pd.read_csv(con_file, index_col='Date', parse_dates=True).sort_index()
    
    df = pd.DataFrame(index=df_oos.index)
    df[price_col] = df_oos[price_col]
    df['OOS_Side'] = df_oos['Primary_Side']
    df['Con_Side'] = df_con['Primary_Side']
    df['Rolling_Vol_20'] = df[price_col].pct_change().rolling(window=20).std()
    
    # Cumulative Bias of Consensus
    df['Con_Cum_Bias'] = df['Con_Side'].cumsum()
    df['Con_Cum_Bias_Slope'] = df['Con_Cum_Bias'] - df['Con_Cum_Bias'].shift(12)
    
    windows = [8, 12, 16, 24, 48]
    results = []
    oos_mask = (df.index >= oos_start) & (df.index <= oos_end)
    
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
        df_base['New_Meta_Target'] = triple_barrier_meta_labeling(df_base, price_col)
        eval_base = df_base.loc[oos_mask]
        
        mask_base = eval_base['New_Meta_Target'].notna()
        n_base = mask_base.sum()
        y_base = eval_base.loc[mask_base, 'New_Meta_Target'].values.astype(int)
        win_base = sum(y_base == 1) / n_base if n_base > 0 else 0
        
        results.append({
            'Asset': asset, 'Strategy': 'Baseline (OOS)', 'Window': w,
            'Trades': n_base, 'Win_Rate': win_base
        })
        
        # 2. Fusion
        df_fusion = df.copy()
        df_fusion['New_Side'] = 0
        long_cond = (df_fusion['OOS_Freq_Bias'] > 0) & (df_fusion['Con_Freq_Bias'] > 0) & (df_fusion['Con_Cum_Bias_Slope'] > 0)
        short_cond = (df_fusion['OOS_Freq_Bias'] < 0) & (df_fusion['Con_Freq_Bias'] < 0) & (df_fusion['Con_Cum_Bias_Slope'] < 0)
        df_fusion.loc[long_cond, 'New_Side'] = 1
        df_fusion.loc[short_cond, 'New_Side'] = -1
        
        df_fusion['New_Meta_Target'] = triple_barrier_meta_labeling(df_fusion, price_col)
        eval_fusion = df_fusion.loc[oos_mask]
        
        mask_fusion = eval_fusion['New_Meta_Target'].notna()
        n_fusion = mask_fusion.sum()
        y_fusion = eval_fusion.loc[mask_fusion, 'New_Meta_Target'].values.astype(int)
        win_fusion = sum(y_fusion == 1) / n_fusion if n_fusion > 0 else 0
        
        results.append({
            'Asset': asset, 'Strategy': '★ Fusion (Double + Slope)', 'Window': w,
            'Trades': n_fusion, 'Win_Rate': win_fusion
        })
        
    return pd.DataFrame(results)

def main():
    base_dir = "/Users/jwlee/project/pred_model"
    
    # 1. GOLD paths
    gold_oos = os.path.join(base_dir, 'pipeline', 'gold', 'outputs', 'gold_strict_oos_final.csv')
    gold_con = os.path.join(base_dir, 'pipeline', 'gold', 'outputs', 'gold_consensus_final.csv')
    
    # 2. USDKRW paths
    usdkrw_oos = os.path.join(base_dir, 'pipeline', 'usdkrw', 'outputs', 'usdkrw_strict_oos_final.csv')
    usdkrw_con = os.path.join(base_dir, 'pipeline', 'usdkrw', 'outputs', 'usdkrw_consensus_final.csv')
    
    print("Running GOLD Fusion Backtest...")
    df_gold = run_asset_fusion('GOLD', 'GOLD_Close', gold_oos, gold_con, oos_end='2026-06-26')
    
    print("Running USDKRW Fusion Backtest...")
    df_usdkrw = run_asset_fusion('USDKRW', 'USDKRW_Close', usdkrw_oos, usdkrw_con, oos_end='2026-06-21')
    
    full_report_path = "/Users/jwlee/.gemini/antigravity/brain/10287b85-9d07-429d-a7c6-92ea1f805776/multi_asset_fusion_report.md"
    
    with open(full_report_path, 'w') as f:
        f.write("# GOLD 및 USDKRW Consensus-OOS Fusion 백테스팅 연구 결과\n\n")
        f.write("본 보고서는 GOLD와 USDKRW 자산군에 대해 OOS 모멘텀 바이어스와 Consensus 모멘텀 바이어스 및 누적 추세를 결합한 삼중 필터 융합 전략의 성과를 기록한 실증 퀀트 리서치 결과입니다.\n\n")
        
        f.write("## 1. GOLD 백테스팅 결과\n\n")
        f.write(df_gold.to_markdown(index=False) + "\n\n")
        
        f.write("## 2. USDKRW 백테스팅 결과\n\n")
        f.write(df_usdkrw.to_markdown(index=False) + "\n\n")
        
    print(f"\n[SUCCESS] Multi-asset fusion research completed! Saved to: {full_report_path}")
    
    print("\nGOLD RESULTS:")
    print(df_gold.to_string(index=False))
    
    print("\nUSDKRW RESULTS:")
    print(df_usdkrw.to_string(index=False))

if __name__ == "__main__":
    main()
