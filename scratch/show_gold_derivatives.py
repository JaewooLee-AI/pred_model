import os
import pandas as pd
import numpy as np

# Re-import target function from our research script
from quant_research_freq_bias import triple_barrier_meta_labeling

def show_gold_details():
    base_dir = "/Users/jwlee/project/pred_model"
    csv_path = os.path.join(base_dir, 'pipeline', 'gold', 'outputs', 'gold_strict_oos_final.csv')
    df = pd.read_csv(csv_path, index_col='Date', parse_dates=True).sort_index()
    oos_mask = (df.index >= '2016-01-08') & (df.index <= '2026-06-26')
    df['Rolling_Vol_20'] = df['GOLD_Close'].pct_change().rolling(window=20).std()
    
    results = []
    windows = [4, 8, 12, 16, 20, 24, 32, 48]
    slopes_k = [1, 2, 4]
    
    for w in windows:
        raw_bull = (df['Primary_Side'] == 1).rolling(window=w, min_periods=1).sum()
        raw_bear = (df['Primary_Side'] == -1).rolling(window=w, min_periods=1).sum()
        freq_bias = (raw_bull - raw_bear) / w
        
        # Strategy 2: Slope (1st Dev)
        for k in slopes_k:
            df_s = df.copy()
            df_s['Freq_Bias'] = freq_bias
            df_s['Slope'] = df_s['Freq_Bias'] - df_s['Freq_Bias'].shift(k)
            df_s['New_Side'] = np.where(df_s['Slope'] > 0.0, 1, np.where(df_s['Slope'] < 0.0, -1, 0))
            df_s['New_Meta_Target'] = triple_barrier_meta_labeling(df_s)
            eval_df = df_s.loc[oos_mask]
            total_pos = eval_df['New_Meta_Target'].sum()
            
            for s_thresh in [0.0, 0.05, 0.1]:
                mask = (eval_df['Slope'].abs() >= s_thresh) & eval_df['New_Meta_Target'].notna()
                n = mask.sum()
                if n >= 10:
                    y = eval_df.loc[mask, 'New_Meta_Target'].values.astype(int)
                    prec = sum(y == 1) / n
                    rec = sum(y == 1) / total_pos if total_pos > 0 else 0
                    f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
                    results.append({
                        'Strategy': 'Slope (1st Dev)', 'Window': w, 'Shift': k, 'MinSlope': s_thresh,
                        'Trades': n, 'Win_Rate': prec, 'F1': f1
                    })
                    
        # Strategy 3: Accel (2nd Dev)
        for k in slopes_k:
            df_a = df.copy()
            df_a['Freq_Bias'] = freq_bias
            df_a['Slope'] = df_a['Freq_Bias'] - df_a['Freq_Bias'].shift(k)
            df_a['Accel'] = df_a['Slope'] - df_a['Slope'].shift(1)
            
            df_a['New_Side'] = 0
            df_a.loc[(df_a['Freq_Bias'] < 0) & (df_a['Accel'] > 0), 'New_Side'] = 1
            df_a.loc[(df_a['Freq_Bias'] > 0) & (df_a['Accel'] < 0), 'New_Side'] = -1
            df_a['New_Meta_Target'] = triple_barrier_meta_labeling(df_a)
            eval_df = df_a.loc[oos_mask]
            total_pos = eval_df['New_Meta_Target'].sum()
            
            for squeeze_limit in [0.0, 0.02, 0.05]:
                mask = (eval_df['Slope'].abs() > squeeze_limit) & eval_df['New_Meta_Target'].notna()
                n = mask.sum()
                if n >= 10:
                    y = eval_df.loc[mask, 'New_Meta_Target'].values.astype(int)
                    prec = sum(y == 1) / n
                    rec = sum(y == 1) / total_pos if total_pos > 0 else 0
                    f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0
                    results.append({
                        'Strategy': 'Accel (2nd Dev)', 'Window': w, 'Shift': k, 'MinSlope': squeeze_limit,
                        'Trades': n, 'Win_Rate': prec, 'F1': f1
                    })
                    
    res = pd.DataFrame(results)
    print("\n=== TOP 5 GOLD SLOPE/ACCEL STRATEGIES BY WIN RATE ===")
    print(res.sort_values('Win_Rate', ascending=False).head(5).to_string(index=False))
    
    print("\n=== TOP 5 GOLD SLOPE/ACCEL STRATEGIES BY F1-SCORE ===")
    print(res.sort_values('F1', ascending=False).head(5).to_string(index=False))

if __name__ == "__main__":
    show_gold_details()
