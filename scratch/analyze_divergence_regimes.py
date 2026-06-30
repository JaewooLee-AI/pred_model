import os
import pandas as pd
import numpy as np

def analyze_divergences(csv_path, asset_name, threshold, bias_window=12, fwd_horizons=[4, 8, 12]):
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        return None
        
    df = pd.read_csv(csv_path)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Calculate Custom_Signal
    df['Custom_Signal'] = np.where(df['Meta_Probability'] >= threshold, df['Primary_Side'], 0)
    
    # Calculate Signal_Energy and Cumulative_Bias
    df['Signal_Energy'] = df['Custom_Signal'] * df['Meta_Probability']
    df['Cumulative_Bias'] = df['Signal_Energy'].rolling(window=bias_window, min_periods=1).sum()
    
    # Calculate Frequency Bias
    raw_bull = (df['Primary_Side'] == 1).rolling(window=bias_window, min_periods=1).sum()
    raw_bear = (df['Primary_Side'] == -1).rolling(window=bias_window, min_periods=1).sum()
    df['Freq_Bias'] = (raw_bull - raw_bear) / bias_window
    
    # Define Close price column
    close_col = f"{asset_name}_Close" if f"{asset_name}_Close" in df.columns else 'SP500_Close' if 'SP500_Close' in df.columns else 'KOSPI_Close'
    
    # Calculate future forward returns
    for h in fwd_horizons:
        df[f'Fwd_Ret_{h}W'] = df[close_col].shift(-h) / df[close_col] - 1
        
    # Classify Divergences
    # Type A: Energy Bias is Negative (< -0.1), Freq Bias is Positive (> 0.1) -> Potential Peak Reversal
    df['Type_A'] = (df['Cumulative_Bias'] < -0.1) & (df['Freq_Bias'] > 0.1)
    
    # Type B: Energy Bias is Positive (> 0.1), Freq Bias is Negative (< -0.1) -> Potential Bottom Reversal
    df['Type_B'] = (df['Cumulative_Bias'] > 0.1) & (df['Freq_Bias'] < -0.1)
    
    # Split into historical and future data
    df_hist = df[df['Date'] < '2026-06-26'].copy()
    df_fut = df[df['Date'] >= '2026-06-26'].copy()
    
    print(f"\n=================== {asset_name} Divergence Regime Analysis ===================")
    
    # Statistics of Type A (Hist)
    type_a_hist = df_hist[df_hist['Type_A']]
    print(f"\n[Type A: Peak Reversal (Energy Bias < 0, Freq Bias > 0)]")
    print(f"Historical occurrences: {len(type_a_hist)} weeks out of {len(df_hist)} ({len(type_a_hist)/len(df_hist)*100:.2f}%)")
    if len(type_a_hist) > 0:
        print("Average Forward Returns after Type A:")
        for h in fwd_horizons:
            ret_mean = type_a_hist[f'Fwd_Ret_{h}W'].mean() * 100
            ret_win_rate = (type_a_hist[f'Fwd_Ret_{h}W'] < 0).mean() * 100 # We want negative returns (price drop)
            print(f"  {h}W Forward Return: {ret_mean:.2f}% | Price Drop Rate: {ret_win_rate:.2f}%")
            
        print("\nSample Historical Type A Periods:")
        # Group contiguous periods to show ranges
        type_a_hist = type_a_hist.copy()
        type_a_hist['diff'] = type_a_hist['Date'].diff().dt.days > 14
        type_a_hist['group'] = type_a_hist['diff'].cumsum()
        groups = type_a_hist.groupby('group')
        for g_id, g_df in list(groups)[:8]:
            start_date = g_df['Date'].min().strftime('%Y-%m-%d')
            end_date = g_df['Date'].max().strftime('%Y-%m-%d')
            start_price = g_df.iloc[0][close_col]
            end_price = g_df.iloc[-1][close_col]
            # Get peak return after end of divergence
            max_drop_12w = g_df[f'Fwd_Ret_12W'].min() * 100
            print(f"  Period: {start_date} ~ {end_date} | Price Range: {start_price:.2f} ~ {end_price:.2f} | Max 12W Drop: {max_drop_12w:.2f}%")
            
    # Statistics of Type B (Hist)
    type_b_hist = df_hist[df_hist['Type_B']]
    print(f"\n[Type B: Bottom Reversal (Energy Bias > 0, Freq Bias < 0)]")
    print(f"Historical occurrences: {len(type_b_hist)} weeks out of {len(df_hist)} ({len(type_b_hist)/len(df_hist)*100:.2f}%)")
    if len(type_b_hist) > 0:
        print("Average Forward Returns after Type B:")
        for h in fwd_horizons:
            ret_mean = type_b_hist[f'Fwd_Ret_{h}W'].mean() * 100
            ret_win_rate = (type_b_hist[f'Fwd_Ret_{h}W'] > 0).mean() * 100 # We want positive returns (price rise)
            print(f"  {h}W Forward Return: {ret_mean:.2f}% | Price Rise Rate: {ret_win_rate:.2f}%")
            
        print("\nSample Historical Type B Periods:")
        type_b_hist = type_b_hist.copy()
        type_b_hist['diff'] = type_b_hist['Date'].diff().dt.days > 14
        type_b_hist['group'] = type_b_hist['diff'].cumsum()
        groups = type_b_hist.groupby('group')
        for g_id, g_df in list(groups)[:8]:
            start_date = g_df['Date'].min().strftime('%Y-%m-%d')
            end_date = g_df['Date'].max().strftime('%Y-%m-%d')
            start_price = g_df.iloc[0][close_col]
            end_price = g_df.iloc[-1][close_col]
            max_rise_12w = g_df[f'Fwd_Ret_12W'].max() * 100
            print(f"  Period: {start_date} ~ {end_date} | Price Range: {start_price:.2f} ~ {end_price:.2f} | Max 12W Rise: {max_rise_12w:.2f}%")
            
    # Future Window Analysis
    print(f"\nFuture Divergences (from 2026-06-26):")
    fut_div = df_fut[df_fut['Type_A'] | df_fut['Type_B']]
    if len(fut_div) == 0:
        print("  No divergence periods predicted in the future window.")
    else:
        for idx, row in fut_div.iterrows():
            div_type = "Type A (Peak Warn)" if row['Type_A'] else "Type B (Bottom Warn)"
            print(f"  Date: {row['Date'].strftime('%Y-%m-%d')} | Type: {div_type} | "
                  f"Cumulative_Bias: {row['Cumulative_Bias']:.3f} | Freq_Bias: {row['Freq_Bias']:.3%}")
                  
    return df

if __name__ == "__main__":
    kospi_csv = "/Users/jwlee/project/pred_model/pipeline/kospi/outputs/kospi_consensus_final.csv"
    sp500_csv = "/Users/jwlee/project/pred_model/pipeline/sp500/outputs/sp500_consensus_final.csv"
    usdkrw_csv = "/Users/jwlee/project/pred_model/pipeline/usdkrw/outputs/usdkrw_consensus_final.csv"
    
    analyze_divergences(kospi_csv, "KOSPI", threshold=0.43)
    analyze_divergences(sp500_csv, "SP500", threshold=0.40)
    analyze_divergences(usdkrw_csv, "USDKRW", threshold=0.40)
