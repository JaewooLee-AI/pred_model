import pandas as pd
import numpy as np

def run_analysis():
    p_new = "data/rebuilt/SP500.csv"
    p_old = "data/rebuilt/SP500_M1980.csv"
    
    print(f"Loading {p_new} and {p_old}...")
    df_new = pd.read_csv(p_new)
    df_old = pd.read_csv(p_old)
    
    df_new['Date'] = pd.to_datetime(df_new['Date'])
    df_old['Date'] = pd.to_datetime(df_old['Date'])
    
    col_new = 'SP500_M1980_F12'
    col_old = 'SP500_M1980_F12'
    
    if col_new not in df_new.columns:
        print(f"Error: {col_new} not found in {p_new}")
        print("Columns in new:", df_new.columns.tolist())
        return
    if col_old not in df_old.columns:
        print(f"Error: {col_old} not found in {p_old}")
        print("Columns in old:", df_old.columns.tolist())
        return
        
    # Merge
    merged = pd.merge(df_new[['Date', col_new]], df_old[['Date', col_old]], on='Date', suffixes=('_new', '_old'))
    valid = merged.dropna()
    print(f"Total overlapping non-null rows: {len(valid)}")
    if len(valid) == 0:
        print("No overlapping non-null data to compare.")
        return
        
    val_new = valid[col_new + '_new']
    val_old = valid[col_old + '_old']
    
    # 1. Correlations
    pearson = val_new.corr(val_old)
    spearman = val_new.corr(val_old, method='spearman')
    
    # 2. Basic Stats
    stats = pd.DataFrame({
        'New (PyTorch CPU)': val_new.describe(),
        'Old (TensorFlow)': val_old.describe()
    })
    
    # 3. Differences
    diff = val_new - val_old
    mae = diff.abs().mean()
    rmse = np.sqrt((diff ** 2).mean())
    max_diff = diff.abs().max()
    exact_matches = (diff == 0).sum()
    
    # 4. Trend alignment (direction of weekly change)
    # diff of consecutive weeks
    valid_sorted = valid.sort_values('Date')
    new_diff = valid_sorted[col_new + '_new'].diff()
    old_diff = valid_sorted[col_old + '_old'].diff()
    
    # direction (1, -1, 0)
    new_dir = np.sign(new_diff.fillna(0))
    old_dir = np.sign(old_diff.fillna(0))
    
    # exclude the first row since diff is NaN
    dir_match = (new_dir.iloc[1:] == old_dir.iloc[1:]).sum()
    total_dirs = len(new_dir) - 1
    dir_match_pct = dir_match / total_dirs * 100 if total_dirs > 0 else 0
    
    # 5. Signal alignment
    new_median = val_new.median()
    old_median = val_old.median()
    sig_new = val_new > new_median
    sig_old = val_old > old_median
    sig_match = (sig_new == sig_old).sum()
    sig_match_pct = sig_match / len(valid) * 100
    
    new_q75 = val_new.quantile(0.75)
    old_q75 = val_old.quantile(0.75)
    top_new = val_new >= new_q75
    top_old = val_old >= old_q75
    top_match = (top_new == top_old).sum()
    top_match_pct = top_match / len(valid) * 100
    
    print("\n=== COMPARISON RESULTS ===")
    print(f"Pearson Correlation: {pearson:.6f}")
    print(f"Spearman Rank Correlation: {spearman:.6f}")
    print(f"Mean Absolute Error (MAE): {mae:.4f}")
    print(f"Root Mean Square Error (RMSE): {rmse:.4f}")
    print(f"Max Absolute Difference: {max_diff:.4f}")
    print(f"Exact Matches: {exact_matches} / {len(valid)} ({exact_matches/len(valid)*100:.2f}%)")
    print(f"Weekly Directional Parity: {dir_match} / {total_dirs} ({dir_match_pct:.2f}%)")
    print(f"Median Trading Signal Concordance: {sig_match} / {len(valid)} ({sig_match_pct:.2f}%)")
    print(f"Top 25% Threshold Signal Concordance: {top_match} / {len(valid)} ({top_match_pct:.2f}%)")
    
    print("\n=== DISTRIBUTION STATS ===")
    print(stats.to_string())
    
    # 6. Sample comparative rows from different eras
    print("\n=== SAMPLE COMPILATION BY ERA ===")
    valid_sorted = valid_sorted.reset_index(drop=True)
    n = len(valid_sorted)
    
    eras = {
        'Early Era (1995-1998)': valid_sorted[valid_sorted['Date'].dt.year <= 1998].head(6),
        'DotCom Bubble (1999-2001)': valid_sorted[(valid_sorted['Date'].dt.year >= 1999) & (valid_sorted['Date'].dt.year <= 2001)].head(6),
        'GFC Era (2007-2009)': valid_sorted[(valid_sorted['Date'].dt.year >= 2007) & (valid_sorted['Date'].dt.year <= 2009)].head(6),
        'Recent Era (2024-2025)': valid_sorted[valid_sorted['Date'].dt.year >= 2024].head(6)
    }
    
    for era_name, era_df in eras.items():
        print(f"\n--- {era_name} ---")
        if not era_df.empty:
            df_print = era_df.copy()
            df_print['Date'] = df_print['Date'].dt.strftime('%Y-%m-%d')
            df_print.columns = ['Date', 'New (PyTorch)', 'Old (TensorFlow)']
            print(df_print.to_string(index=False))
        else:
            print("No data in this range.")

if __name__ == '__main__':
    run_analysis()
