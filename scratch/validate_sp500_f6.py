import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from scipy.stats import pearsonr

def validate_f6_score():
    input_file = 'output/SP500.csv'
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return
        
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    
    col_score = 'SP500_VOL4_M1980_F6'
    
    if col_score not in df.columns:
        print(f"Error: Column {col_score} not found.")
        return
        
    # Drop NaNs
    df_valid = df.dropna(subset=[col_score, 'SP500_Close']).copy()
    
    # Calculate Actual 6-Week Forward Return
    # F6 means 6 weeks in the future. Shift negative to bring future close to current row
    df_valid['Actual_F6_Return'] = df_valid['SP500_Close'].shift(-6) / df_valid['SP500_Close'] - 1.0
    
    # Calculate Actual 6-Week Forward Volatility (If VOL_4_Close is available)
    if 'VOL_4_Close' in df_valid.columns:
        df_valid['Actual_F6_VOL'] = df_valid['VOL_4_Close'].shift(-6)
    else:
        df_valid['Actual_F6_VOL'] = np.nan
        
    # Drop rows where future data is not yet available (the very recent dates)
    df_eval = df_valid.dropna(subset=['Actual_F6_Return']).copy()
    
    if len(df_eval) == 0:
        print("Not enough historical data to validate.")
        return
        
    # ---------------------------------------------------------
    # STATISTICS
    # ---------------------------------------------------------
    corr_return, p_return = pearsonr(df_eval[col_score], df_eval['Actual_F6_Return'])
    
    print(f"--- F6 VALIDATION STATISTICS ---")
    print(f"Total Evaluated Weeks: {len(df_eval)}")
    print(f"Pearson Correlation (Score vs Actual F6 Return): {corr_return:.4f} (p-value: {p_return:.4e})")
    
    if not df_eval['Actual_F6_VOL'].isna().all():
        df_eval_vol = df_eval.dropna(subset=['Actual_F6_VOL'])
        corr_vol, p_vol = pearsonr(df_eval_vol[col_score], df_eval_vol['Actual_F6_VOL'])
        print(f"Pearson Correlation (Score vs Actual F6 VOL_4): {corr_vol:.4f} (p-value: {p_vol:.4e})")
        
    # Extreme Signals
    high_score = df_eval[df_eval[col_score] >= 80]
    low_score = df_eval[df_eval[col_score] <= 20]
    
    print(f"\n--- EXTREME SIGNAL PERFORMANCE ---")
    print(f"Scores >= 80 (Overbought/Melt-up): Count = {len(high_score)}, Avg F6 Return = {high_score['Actual_F6_Return'].mean()*100:.2f}%")
    print(f"Scores <= 20 (Oversold/Crash): Count = {len(low_score)}, Avg F6 Return = {low_score['Actual_F6_Return'].mean()*100:.2f}%")
    
    # ---------------------------------------------------------
    # BUCKETING (Deciles)
    # ---------------------------------------------------------
    # Group scores into bins of 10 (0-10, 10-20, ... 90-100)
    bins = np.arange(0, 101, 10)
    df_eval['Score_Bin'] = pd.cut(df_eval[col_score], bins=bins, include_lowest=True, right=False)
    
    bucket_stats = df_eval.groupby('Score_Bin')['Actual_F6_Return'].mean() * 100 # In percentage
    bucket_counts = df_eval.groupby('Score_Bin')['Actual_F6_Return'].count()
    
    # ---------------------------------------------------------
    # PLOTTING
    # ---------------------------------------------------------
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 7))
    
    # Plot 1: Scatter Plot
    ax1.scatter(df_eval[col_score], df_eval['Actual_F6_Return'] * 100, alpha=0.3, color='cyan', s=15)
    
    # Fit line
    z = np.polyfit(df_eval[col_score], df_eval['Actual_F6_Return'] * 100, 1)
    p = np.poly1d(z)
    ax1.plot(df_eval[col_score], p(df_eval[col_score]), color='lime', linewidth=2, linestyle='--')
    
    ax1.axhline(0, color='white', linestyle='--', alpha=0.5)
    ax1.set_title(f'Scatter: F6 Score vs Actual 6-Week Return\nCorrelation: {corr_return:.2f}', color='white', fontsize=14)
    ax1.set_xlabel('M1980 F6 Score', color='white', fontsize=12)
    ax1.set_ylabel('Actual 6-Week Forward Return (%)', color='white', fontsize=12)
    ax1.grid(True, alpha=0.2)
    
    # Plot 2: Bar Chart by Decile
    x_labels = [f"{b.left}-{b.right}" for b in bucket_stats.index]
    bars = ax2.bar(x_labels, bucket_stats.values, color=['red' if v < 0 else 'lime' for v in bucket_stats.values])
    
    ax2.axhline(0, color='white', linestyle='-', alpha=0.8)
    ax2.set_title('Avg 6-Week Return by Score Bucket', color='white', fontsize=14)
    ax2.set_xlabel('Score Deciles', color='white', fontsize=12)
    ax2.set_ylabel('Avg Forward Return (%)', color='white', fontsize=12)
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.2)
    
    # Add count labels on top of bars
    for bar, count in zip(bars, bucket_counts.values):
        yval = bar.get_height()
        offset = 0.5 if yval >= 0 else -1.5
        ax2.text(bar.get_x() + bar.get_width()/2.0, yval + offset, f'n={count}', ha='center', va='bottom' if yval >=0 else 'top', color='white', fontsize=9)
    
    plt.tight_layout()
    output_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/SP500_F6_Validation.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Successfully generated: {output_path}")

if __name__ == '__main__':
    validate_f6_score()
