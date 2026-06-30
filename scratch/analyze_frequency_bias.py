import os
import pandas as pd
import numpy as np

def analyze_frequency_bias(csv_path, asset_name, threshold, bias_window=12, future_start_date='2026-06-26'):
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        return
    
    df = pd.read_csv(csv_path)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Calculate Custom_Signal
    df['Custom_Signal'] = np.where(df['Meta_Probability'] >= threshold, df['Primary_Side'], 0)
    
    # Calculate Signal_Energy & Cumulative_Bias (Existing)
    df['Signal_Energy'] = df['Custom_Signal'] * df['Meta_Probability']
    df['Cumulative_Bias'] = df['Signal_Energy'].rolling(window=bias_window, min_periods=1).sum()
    
    # 1. Unfiltered Frequency Bias (Using raw Primary_Side: 1 vs -1)
    df['Raw_Bull_Count'] = (df['Primary_Side'] == 1).rolling(window=bias_window).sum()
    df['Raw_Bear_Count'] = (df['Primary_Side'] == -1).rolling(window=bias_window).sum()
    # Normalized between -1 and 1
    df['Unfiltered_Freq_Bias'] = (df['Raw_Bull_Count'] - df['Raw_Bear_Count']) / bias_window
    
    # 2. Filtered Frequency Bias (Using Custom_Signal: 1 vs -1, ignoring 0)
    df['Filt_Bull_Count'] = (df['Custom_Signal'] == 1).rolling(window=bias_window).sum()
    df['Filt_Bear_Count'] = (df['Custom_Signal'] == -1).rolling(window=bias_window).sum()
    # Normalized between -1 and 1
    df['Filtered_Freq_Bias'] = (df['Filt_Bull_Count'] - df['Filt_Bear_Count']) / bias_window
    
    # Analyze correlation between Cumulative_Bias and Freq_Bias
    df_hist = df[df['Date'] < future_start_date].copy()
    df_fut = df[df['Date'] >= future_start_date].copy()
    
    corr_unfilt = df_hist['Cumulative_Bias'].corr(df_hist['Unfiltered_Freq_Bias'])
    corr_filt = df_hist['Cumulative_Bias'].corr(df_hist['Filtered_Freq_Bias'])
    
    print(f"\n=================== {asset_name} Frequency Bias Analysis ===================")
    print(f"Historical Correlation: Cumulative_Bias vs Unfiltered_Freq_Bias: {corr_unfilt:.4f}")
    print(f"Historical Correlation: Cumulative_Bias vs Filtered_Freq_Bias: {corr_filt:.4f}")
    
    # Analyze mismatch/divergence cases
    # Example: When Cumulative_Bias is positive, but Freq_Bias is negative (whipsaw/outlier warning)
    divergences = df_hist[
        ((df_hist['Cumulative_Bias'] > 1.0) & (df_hist['Unfiltered_Freq_Bias'] < -0.2)) |
        ((df_hist['Cumulative_Bias'] < -1.0) & (df_hist['Unfiltered_Freq_Bias'] > 0.2))
    ]
    print(f"Divergence weeks detected historically: {len(divergences)} out of {len(df_hist)} ({len(divergences)/len(df_hist)*100:.2f}%)")
    
    # Print future window
    print(f"\nFuture Window Analysis (from {future_start_date}):")
    close_col = f"{asset_name}_Close" if f"{asset_name}_Close" in df.columns else 'SP500_Close' if 'SP500_Close' in df.columns else 'KOSPI_Close'
    
    for idx, row in df_fut.iterrows():
        print(f"Date: {row['Date'].strftime('%Y-%m-%d')} | Price: {row[close_col]:.2f} | "
              f"Cumulative_Bias: {row['Cumulative_Bias']:.3f} | "
              f"Unfilt_Freq_Bias (Raw Dots): {row['Unfiltered_Freq_Bias']:.3f} (Bull:{int(row['Raw_Bull_Count'])}/Bear:{int(row['Raw_Bear_Count'])}) | "
              f"Filt_Freq_Bias (Shaded Dots): {row['Filtered_Freq_Bias']:.3f} (Bull:{int(row['Filt_Bull_Count'])}/Bear:{int(row['Filt_Bear_Count'])})")

if __name__ == "__main__":
    kospi_csv = "/Users/jwlee/project/pred_model/pipeline/kospi/outputs/kospi_consensus_final.csv"
    sp500_csv = "/Users/jwlee/project/pred_model/pipeline/sp500/outputs/sp500_consensus_final.csv"
    usdkrw_csv = "/Users/jwlee/project/pred_model/pipeline/usdkrw/outputs/usdkrw_consensus_final.csv"
    
    analyze_frequency_bias(kospi_csv, "KOSPI", threshold=0.43)
    analyze_frequency_bias(sp500_csv, "SP500", threshold=0.40)
    analyze_frequency_bias(usdkrw_csv, "USDKRW", threshold=0.40)
