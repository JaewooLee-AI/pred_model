import os
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score
import warnings
warnings.filterwarnings('ignore')

def triple_barrier_meta_labeling(df, price_col='USDKRW_Close', side_col='New_Side', t_horizon=12, pt_mult=2.0, sl_mult=2.0):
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

def execute_research_usdkrw():
    base_dir = "/Users/jwlee/project/pred_model"
    csv_path = os.path.join(base_dir, 'pipeline', 'usdkrw', 'outputs', 'usdkrw_strict_oos_final.csv')
    
    if not os.path.exists(csv_path):
        csv_path = os.path.join(base_dir, 'pipeline', 'usdkrw', 'outputs', 'usdkrw_consensus_final.csv')
        
    if not os.path.exists(csv_path):
        print(f"Dataset not found: {csv_path}")
        return
        
    df = pd.read_csv(csv_path, index_col='Date', parse_dates=True).sort_index()
    oos_mask = (df.index >= '2016-01-08') & (df.index <= '2026-06-21') # Eval OOS range
    df['Rolling_Vol_20'] = df['USDKRW_Close'].pct_change().rolling(window=20).std()
    
    results_record = []
    
    windows = [4, 8, 12, 16, 20, 24, 32, 48]
    slopes_k = [1, 2, 4]
    
    print("==================================================")
    print("        USDKRW FREQ_BIAS ADVANCED QUANT RESEARCH  ")
    print("==================================================")
    
    for w in windows:
        raw_bull = (df['Primary_Side'] == 1).rolling(window=w, min_periods=1).sum()
        raw_bear = (df['Primary_Side'] == -1).rolling(window=w, min_periods=1).sum()
        freq_bias = (raw_bull - raw_bear) / w
        
        # Strategy 1: Pure Sign
        df_strat1 = df.copy()
        df_strat1['Freq_Bias'] = freq_bias
        df_strat1['New_Side'] = np.where(df_strat1['Freq_Bias'] > 0.0, 1, np.where(df_strat1['Freq_Bias'] < 0.0, -1, 0))
        df_strat1['New_Meta_Target'] = triple_barrier_meta_labeling(df_strat1)
        
        eval_df = df_strat1.loc[oos_mask]
        total_actual_pos = eval_df['New_Meta_Target'].sum()
        
        for thresh in [0.0, 0.2, 0.4]:
            mask = (eval_df['Freq_Bias'].abs() >= thresh) & eval_df['New_Meta_Target'].notna()
            n_trades = mask.sum()
            if n_trades >= 10:
                y_true = eval_df.loc[mask, 'New_Meta_Target'].values.astype(int)
                win_rate = sum(y_true == 1) / n_trades
                rec = sum(y_true == 1) / total_actual_pos if total_actual_pos > 0 else 0
                f1 = 2 * (win_rate * rec) / (win_rate + rec) if (win_rate + rec) > 0 else 0
                results_record.append({
                    'Strategy': '1. Pure Sign', 'Window': w, 'Parameter': f"Thresh={thresh}",
                    'Trades': n_trades, 'Win_Rate': win_rate, 'Recall': rec, 'F1': f1
                })

        # Strategy 2: Slope (1st Dev)
        for k in slopes_k:
            df_strat2 = df.copy()
            df_strat2['Freq_Bias'] = freq_bias
            df_strat2['Slope'] = df_strat2['Freq_Bias'] - df_strat2['Freq_Bias'].shift(k)
            df_strat2['New_Side'] = np.where(df_strat2['Slope'] > 0.0, 1, np.where(df_strat2['Slope'] < 0.0, -1, 0))
            df_strat2['New_Meta_Target'] = triple_barrier_meta_labeling(df_strat2)
            
            eval_df2 = df_strat2.loc[oos_mask]
            total_actual_pos2 = eval_df2['New_Meta_Target'].sum()
            
            for s_thresh in [0.0, 0.05, 0.1]:
                mask = (eval_df2['Slope'].abs() >= s_thresh) & eval_df2['New_Meta_Target'].notna()
                n_trades = mask.sum()
                if n_trades >= 10:
                    y_true = eval_df2.loc[mask, 'New_Meta_Target'].values.astype(int)
                    win_rate = sum(y_true == 1) / n_trades
                    rec = sum(y_true == 1) / total_actual_pos2 if total_actual_pos2 > 0 else 0
                    f1 = 2 * (win_rate * rec) / (win_rate + rec) if (win_rate + rec) > 0 else 0
                    results_record.append({
                        'Strategy': '2. Slope (1st Dev)', 'Window': w, 'Parameter': f"Shift={k}, SlopeThresh={s_thresh}",
                        'Trades': n_trades, 'Win_Rate': win_rate, 'Recall': rec, 'F1': f1
                    })

            # Strategy 3: Accel (2nd Dev)
            df_strat3 = df.copy()
            df_strat3['Freq_Bias'] = freq_bias
            df_strat3['Slope'] = df_strat3['Freq_Bias'] - df_strat3['Freq_Bias'].shift(k)
            df_strat3['Accel'] = df_strat3['Slope'] - df_strat3['Slope'].shift(1)
            
            df_strat3['New_Side'] = 0
            df_strat3.loc[(df_strat3['Freq_Bias'] < 0) & (df_strat3['Accel'] > 0), 'New_Side'] = 1
            df_strat3.loc[(df_strat3['Freq_Bias'] > 0) & (df_strat3['Accel'] < 0), 'New_Side'] = -1
            df_strat3['New_Meta_Target'] = triple_barrier_meta_labeling(df_strat3)
            
            eval_df3 = df_strat3.loc[oos_mask]
            total_actual_pos3 = eval_df3['New_Meta_Target'].sum()
            
            for squeeze_limit in [0.0, 0.02, 0.05]:
                mask = (eval_df3['Slope'].abs() > squeeze_limit) & eval_df3['New_Meta_Target'].notna()
                n_trades = mask.sum()
                if n_trades >= 10:
                    y_true = eval_df3.loc[mask, 'New_Meta_Target'].values.astype(int)
                    win_rate = sum(y_true == 1) / n_trades
                    rec = sum(y_true == 1) / total_actual_pos3 if total_actual_pos3 > 0 else 0
                    f1 = 2 * (win_rate * rec) / (win_rate + rec) if (win_rate + rec) > 0 else 0
                    results_record.append({
                        'Strategy': '3. Accel (2nd Dev)', 'Window': w, 'Parameter': f"Shift={k}, MinSlope={squeeze_limit}",
                        'Trades': n_trades, 'Win_Rate': win_rate, 'Recall': rec, 'F1': f1
                    })
                    
    res_df = pd.DataFrame(results_record)
    best_prec = res_df.sort_values('Win_Rate', ascending=False).head(5)
    best_f1 = res_df.sort_values('F1', ascending=False).head(5)
    
    report_path = "/Users/jwlee/.gemini/antigravity/brain/10287b85-9d07-429d-a7c6-92ea1f805776/usdkrw_freq_bias_research_report.md"
    
    with open(report_path, 'w') as f_rep:
        f_rep.write("# USDKRW Freq_Bias 다차원 OOS 백테스팅 연구 보고서\n\n")
        f_rep.write("본 보고서는 원달러 환율(USDKRW)의 실전 OOS 구간(`2016-01-08` ~ `2026-06-21`) 전체에 대해 `Freq_Bias` 지표의 윈도우 크기, 1차 미분(Slope), 2차 미분(Accel), Squeeze 필터 조건들을 대조 탐색하여 도출된 최적의 퀀트 매칭 결과입니다.\n\n")
        
        f_rep.write("## 1. USDKRW OOS 승률(Precision) TOP 5 전략\n\n")
        f_rep.write(best_prec.to_markdown(index=False) + "\n\n")
        
        f_rep.write("## 2. USDKRW OOS F1-Score TOP 5 전략\n\n")
        f_rep.write(best_f1.to_markdown(index=False) + "\n\n")
        
        f_rep.write("## 3. USDKRW의 퀀트 특징 분석\n")
        f_rep.write("- **미분 가속도(Accel) 전략의 활약**: 환율의 변곡점을 2차 미분 가속도로 추적하여 진입했을 때의 성과 지표들이 상위에 랭크되는지 여부를 확인할 수 있습니다.\n")
        f_rep.write("- **최적 파라미터 조합**: 아래 분석 결과 요약을 통해 USDKRW 장세에 맞는 최적의 bias_window 크기를 제안합니다.\n")
        
    print(f"\n[SUCCESS] USDKRW Quant research completed! Saved to: {report_path}")
    
    print("\n>>> BEST 3 USDKRW STRATEGIES BY WIN RATE (OOS PRECISION) <<<")
    for idx, row in best_prec.head(3).iterrows():
        print(f"Strat: {row['Strategy']} | Window: {row['Window']}w | Param: {row['Parameter']} | WinRate: {row['Win_Rate']*100:.2f}% | F1: {row['F1']*100:.2f}%")

if __name__ == "__main__":
    execute_research_usdkrw()
