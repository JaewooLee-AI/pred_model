import os
import pandas as pd
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
import warnings
warnings.filterwarnings('ignore')

def triple_barrier_meta_labeling(df, price_col='GOLD_Close', side_col='New_Side', t_horizon=12, pt_mult=2.0, sl_mult=2.0):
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

def backtest_freq_bias_strategy():
    base_dir = "/Users/jwlee/project/pred_model"
    csv_path = os.path.join(base_dir, 'pipeline', 'gold', 'outputs', 'gold_consensus_final.csv')
    
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        return
        
    df = pd.read_csv(csv_path, index_col='Date', parse_dates=True).sort_index()
    
    # Strictly evaluate on OOS period: 2016-01-08 to 2026-06-26
    oos_mask = (df.index >= '2016-01-08') & (df.index <= '2026-06-26')
    
    # We will test two rolling windows for Freq_Bias: 12 weeks and 24 weeks
    for w in [12, 24]:
        print(f"\n==================================================")
        print(f"  Freq_Bias Strategy Performance (Rolling Window: {w}w)")
        print(f"==================================================")
        
        df_oos = df.copy()
        
        # 1. Compute Freq_Bias based on the Primary_Side
        raw_bull = (df_oos['Primary_Side'] == 1).rolling(window=w, min_periods=1).sum()
        raw_bear = (df_oos['Primary_Side'] == -1).rolling(window=w, min_periods=1).sum()
        df_oos['Freq_Bias'] = (raw_bull - raw_bear) / w
        
        # 2. Define trading direction based on the sign of Freq_Bias
        # If Freq_Bias > 0, we go Long (1). If Freq_Bias < 0, we go Short (-1). If 0, no trade.
        df_oos['New_Side'] = np.where(df_oos['Freq_Bias'] > 0, 1, np.where(df_oos['Freq_Bias'] < 0, -1, 0))
        
        # 3. Compute dynamic target labeling for this new entry direction
        df_oos['Rolling_Vol_20'] = df_oos['GOLD_Close'].pct_change().rolling(window=20).std()
        df_oos['New_Meta_Target'] = triple_barrier_meta_labeling(
            df_oos, price_col='GOLD_Close', side_col='New_Side', t_horizon=12, pt_mult=2.0, sl_mult=2.0
        )
        
        # Slice only the OOS evaluation subset
        df_eval = df_oos.loc[oos_mask]
        
        # 4. Grid search different entry thresholds (min strength of bias to enter a trade)
        print(f"{'Threshold':<10} | {'Trades':<8} | {'Win Rate (Prec)':<16} | {'Recall':<8} | {'F1-Score':<10}")
        print("-"*60)
        
        for thresh in np.arange(0.0, 0.9, 0.1):
            # We enter a trade only if the absolute bias is >= thresh
            entry_mask = (df_eval['Freq_Bias'].abs() >= thresh) & df_eval['New_Meta_Target'].notna()
            
            n_trades = entry_mask.sum()
            if n_trades == 0:
                print(f"{thresh:<10.1f} | {0:<8} | {'0.00%':<16} | {'0.00%':<8} | {'0.00%':<10}")
                continue
                
            y_true = df_eval.loc[entry_mask, 'New_Meta_Target'].values.astype(int)
            # Since we filter by entry_mask, the predicted label for all entered trades is 1 (Success entry)
            y_pred = np.ones(len(y_true))
            
            # Note: For binary classification of the "Success" class (1):
            # Precision = True Positives / (True Positives + False Positives) = Win Rate of entered trades
            # Recall = True Positives / (Total Actual Positives in OOS period)
            
            total_actual_positives = df_eval['New_Meta_Target'].sum()
            true_positives = sum(y_true == 1)
            
            prec = true_positives / n_trades
            rec = true_positives / total_actual_positives if total_actual_positives > 0 else 0.0
            f1 = 2 * (prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
            
            print(f"{thresh:<10.1f} | {n_trades:<8} | {prec*100:<15.2f}% | {rec*100:<7.1f}% | {f1*100:<9.2f}%")
            
if __name__ == "__main__":
    backtest_freq_bias_strategy()
