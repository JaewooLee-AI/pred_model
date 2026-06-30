import pandas as pd
import numpy as np
from fastdtw import fastdtw
from scipy.spatial.distance import euclidean
from sklearn.metrics import roc_auc_score, mean_squared_error
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

def main():
    print("Loading integrated SP500 master file...")
    df = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)
    df = df.sort_index()
    
    # 1. Feature Engineering (v1.1)
    df['Spread_6_24'] = df['SP500_M1980_F6'] - df['SP500_M1980_F24']
    df['Velocity_4w'] = df['Spread_6_24'] - df['Spread_6_24'].shift(4)
    
    df['SP500_Close'] = df['SP500_Close'].ffill()
    
    # Drop NaNs
    eval_df = df[['SP500_Close', 'Spread_6_24', 'Velocity_4w']].dropna()
    
    horizons = [4, 12, 24, 36, 50]
    pattern_len = 24
    
    # We will test DTW starting from the year 2005 to 2025 (to have enough history 1980-2005)
    # We evaluate every 8 weeks to speed up the backtest
    test_indices = [i for i in range(len(eval_df)) if eval_df.index[i].year >= 2005 and i % 8 == 0]
    
    print(f"Total evaluation points (2005-2025): {len(test_indices)}")
    
    results = []
    
    # Standardize features globally or locally? Locally (z-score of the pattern) is better for shape matching
    def normalize(series):
        if series.std() == 0:
            return series - series.mean()
        return (series - series.mean()) / series.std()

    for t_idx in tqdm(test_indices, desc="Backtesting DTW"):
        # The target date
        t_date = eval_df.index[t_idx]
        
        # Make sure we have enough future to evaluate
        if t_idx + max(horizons) >= len(eval_df):
            continue
            
        # Extract current pattern (T-24 to T)
        curr_pattern = eval_df.iloc[t_idx-pattern_len:t_idx][['Spread_6_24', 'Velocity_4w']].values
        curr_pattern_norm = (curr_pattern - curr_pattern.mean(axis=0)) / (curr_pattern.std(axis=0) + 1e-8)
        
        # Search history: from start up to T-50-24 (to avoid any overlap with current pattern and its future)
        max_hist_idx = t_idx - max(horizons) - pattern_len - 1
        
        distances = []
        for hist_idx in range(pattern_len, max_hist_idx, 2): # stride of 2 for speed
            hist_pattern = eval_df.iloc[hist_idx-pattern_len:hist_idx][['Spread_6_24', 'Velocity_4w']].values
            hist_pattern_norm = (hist_pattern - hist_pattern.mean(axis=0)) / (hist_pattern.std(axis=0) + 1e-8)
            
            distance, _ = fastdtw(curr_pattern_norm, hist_pattern_norm, dist=euclidean)
            distances.append((distance, hist_idx))
            
        distances.sort(key=lambda x: x[0])
        top_5 = distances[:5]
        
        # Calculate actual future returns at t_idx
        actual_returns = {}
        for h in horizons:
            ret = (eval_df['SP500_Close'].iloc[t_idx+h] - eval_df['SP500_Close'].iloc[t_idx]) / eval_df['SP500_Close'].iloc[t_idx]
            actual_returns[h] = ret
            
        # Calculate predicted returns using K=1 and K=5
        pred_k1 = {}
        pred_k5 = {}
        
        for h in horizons:
            # K=1
            top1_idx = top_5[0][1]
            ret_k1 = (eval_df['SP500_Close'].iloc[top1_idx+h] - eval_df['SP500_Close'].iloc[top1_idx]) / eval_df['SP500_Close'].iloc[top1_idx]
            pred_k1[h] = ret_k1
            
            # K=5
            ret_k5 = 0
            for _, idx in top_5:
                ret_k5 += (eval_df['SP500_Close'].iloc[idx+h] - eval_df['SP500_Close'].iloc[idx]) / eval_df['SP500_Close'].iloc[idx]
            pred_k5[h] = ret_k5 / 5
            
        row = {'Date': t_date}
        for h in horizons:
            row[f'Actual_{h}w'] = actual_returns[h]
            row[f'K1_Pred_{h}w'] = pred_k1[h]
            row[f'K5_Pred_{h}w'] = pred_k5[h]
            row[f'K1_Err_{h}w'] = abs(pred_k1[h] - actual_returns[h])
            row[f'K5_Err_{h}w'] = abs(pred_k5[h] - actual_returns[h])
            
        results.append(row)
        
    res_df = pd.DataFrame(results)
    
    print("\n=== DTW Backtest Results: Mean Absolute Error (MAE) ===")
    summary = []
    for h in horizons:
        mae_k1 = res_df[f'K1_Err_{h}w'].mean()
        mae_k5 = res_df[f'K5_Err_{h}w'].mean()
        summary.append({'Horizon': f'{h}w', 'K=1 (MAE)': round(mae_k1, 4), 'K=5 (MAE)': round(mae_k5, 4)})
        
    sum_df = pd.DataFrame(summary).set_index('Horizon')
    print(sum_df.to_string())

if __name__ == "__main__":
    main()
