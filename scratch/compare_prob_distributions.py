import os
import pandas as pd
import numpy as np

def compare_distributions():
    assets = ['kospi', 'sp500', 'usdkrw', 'gold']
    base_dir = "/Users/jwlee/project/pred_model"
    cutoff_date = "2026-07-03"
    
    results = []
    for a in assets:
        csv_path = os.path.join(base_dir, 'pipeline', a, 'outputs', f'{a}_consensus_final.csv')
        threshold_path = os.path.join(base_dir, 'pipeline', a, 'models', 'meta_threshold.txt')
        
        if not os.path.exists(csv_path):
            print(f"File not found: {csv_path}")
            continue
            
        df = pd.read_csv(csv_path)
        df['Date'] = pd.to_datetime(df['Date'])
        
        # Load optimized threshold
        t = 0.50
        if os.path.exists(threshold_path):
            with open(threshold_path, 'r') as f_t:
                try:
                    t = float(f_t.readline().strip())
                except:
                    pass
                    
        hist_df = df[df['Date'] < cutoff_date]
        fut_df = df[df['Date'] >= cutoff_date]
        
        hist_mean = hist_df['Meta_Probability'].mean()
        hist_std = hist_df['Meta_Probability'].std()
        
        fut_mean = fut_df['Meta_Probability'].mean() if len(fut_df) > 0 else np.nan
        fut_std = fut_df['Meta_Probability'].std() if len(fut_df) > 0 else np.nan
        
        fut_break_ratio = (fut_df['Meta_Probability'] >= t).mean() if len(fut_df) > 0 else 0.0
        
        results.append({
            'Asset': a.upper(),
            'Threshold': t,
            'Hist_Mean': hist_mean,
            'Hist_Std': hist_std,
            'Fut_Mean': fut_mean,
            'Fut_Std': fut_std,
            'Fut_Break_Ratio': fut_break_ratio
        })
        
    print("\n" + "="*85)
    print(f"{'Asset':<10} | {'Thresh':<8} | {'Hist Mean/Std':<15} | {'Fut Mean/Std':<15} | {'Fut Active % (Signal)':<22}")
    print("-"*85)
    for r in results:
        print(f"{r['Asset']:<10} | {r['Threshold']:<8.2f} | {r['Hist_Mean']:<6.3f} / {r['Hist_Std']:<6.3f} | {r['Fut_Mean']:<6.3f} / {r['Fut_Std']:<6.3f} | {r['Fut_Break_Ratio']*100:<19.1f}%")
    print("="*85 + "\n")

if __name__ == "__main__":
    compare_distributions()
