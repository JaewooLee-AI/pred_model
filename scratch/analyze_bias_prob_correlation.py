import os
import pandas as pd
import numpy as np

def calculate_metrics(csv_path, threshold, bias_window=12, correlation_window=26):
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        return None
    
    df = pd.read_csv(csv_path)
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Calculate Custom_Signal
    df['Custom_Signal'] = np.where(df['Meta_Probability'] >= threshold, df['Primary_Side'], 0)
    
    # Calculate Signal_Energy
    df['Signal_Energy'] = df['Custom_Signal'] * df['Meta_Probability']
    
    # Calculate Cumulative_Bias
    df['Cumulative_Bias'] = df['Signal_Energy'].rolling(window=bias_window, min_periods=1).sum()
    
    # Calculate Rolling Correlation between Meta_Probability and Cumulative_Bias
    df['Prob_Bias_Corr'] = df['Meta_Probability'].rolling(window=correlation_window).corr(df['Cumulative_Bias'])
    
    return df

def analyze_asset(asset_name, csv_path, threshold, future_start_date='2026-06-26'):
    print(f"\n=================== Analyzing {asset_name} ===================")
    df = calculate_metrics(csv_path, threshold)
    if df is None:
        return
    
    # Split into historical and future data
    df_hist = df[df['Date'] < future_start_date].copy()
    df_fut = df[df['Date'] >= future_start_date].copy()
    
    print(f"Total historical data points: {len(df_hist)}")
    print(f"Total future data points: {len(df_fut)}")
    
    # Overall correlation stats
    overall_corr = df_hist['Meta_Probability'].corr(df_hist['Cumulative_Bias'])
    print(f"Overall Hist Correlation between Meta_Prob and Cumulative_Bias: {overall_corr:.4f}")
    
    # Correlation by market regimes (using 12-week forward price return as regime indicator)
    # If 12-week forward return > 3% -> Bullish regime
    # If 12-week forward return < -3% -> Bearish regime
    # Else -> Ranging regime
    close_col = f"{asset_name}_Close" if f"{asset_name}_Close" in df.columns else 'SP500_Close' if 'SP500_Close' in df.columns else 'KOSPI_Close'
    
    df_hist['Fwd_Return_12W'] = df_hist[close_col].shift(-12) / df_hist[close_col] - 1
    
    bull_regime = df_hist[df_hist['Fwd_Return_12W'] > 0.03]
    bear_regime = df_hist[df_hist['Fwd_Return_12W'] < -0.03]
    range_regime = df_hist[(df_hist['Fwd_Return_12W'] >= -0.03) & (df_hist['Fwd_Return_12W'] <= 0.03)]
    
    print("\nRegime-based Analysis (Historical):")
    print(f"Bullish Regime Correlation: {bull_regime['Meta_Probability'].corr(bull_regime['Cumulative_Bias']):.4f} (Count: {len(bull_regime)})")
    print(f"Bearish Regime Correlation: {bear_regime['Meta_Probability'].corr(bear_regime['Cumulative_Bias']):.4f} (Count: {len(bear_regime)})")
    print(f"Ranging Regime Correlation: {range_regime['Meta_Probability'].corr(range_regime['Cumulative_Bias']):.4f} (Count: {len(range_regime)})")
    
    # Specific Historical Crisis Analysis
    # 2000 IT Bubble: 2000-01-01 to 2002-12-31
    it_bubble = df_hist[(df_hist['Date'] >= '2000-01-01') & (df_hist['Date'] <= '2002-12-31')]
    print(f"2000 IT Bubble Correlation: {it_bubble['Meta_Probability'].corr(it_bubble['Cumulative_Bias']):.4f}")
    
    # 2008 Financial Crisis: 2008-01-01 to 2009-06-30
    fin_crisis = df_hist[(df_hist['Date'] >= '2008-01-01') & (df_hist['Date'] <= '2009-06-30')]
    print(f"2008 Financial Crisis Correlation: {fin_crisis['Meta_Probability'].corr(fin_crisis['Cumulative_Bias']):.4f}")
    
    # 2020 COVID Crash and Recovery: 2020-01-01 to 2021-12-31
    covid_era = df_hist[(df_hist['Date'] >= '2020-01-01') & (df_hist['Date'] <= '2021-12-31')]
    print(f"2020 COVID Era Correlation: {covid_era['Meta_Probability'].corr(covid_era['Cumulative_Bias']):.4f}")
    
    # Analyzing rolling correlation distribution
    print("\nRolling Correlation (26W Window) Statistics:")
    print(df_hist['Prob_Bias_Corr'].describe())
    
    # Identify periods of high/low/negative correlation
    # We want to see how often correlation is positive vs negative
    pos_corr_pct = (df_hist['Prob_Bias_Corr'] > 0.3).mean() * 100
    neg_corr_pct = (df_hist['Prob_Bias_Corr'] < -0.3).mean() * 100
    neutral_corr_pct = ((df_hist['Prob_Bias_Corr'] >= -0.3) & (df_hist['Prob_Bias_Corr'] <= 0.3)).mean() * 100
    print(f"Time Spent in Positive Correlation (>0.3): {pos_corr_pct:.2f}%")
    print(f"Time Spent in Negative Correlation (<-0.3): {neg_corr_pct:.2f}%")
    print(f"Time Spent in Neutral Correlation (-0.3 to 0.3): {neutral_corr_pct:.2f}%")
    
    # Future Window Analysis
    print(f"\nFuture Window Analysis ({future_start_date} onwards):")
    for idx, row in df_fut.iterrows():
        print(f"Date: {row['Date'].strftime('%Y-%m-%d')} | Price: {row[close_col]:.2f} | Meta_Prob: {row['Meta_Probability']:.4f} | Primary_Side: {row['Primary_Side']} | Custom_Sig: {row['Custom_Signal']} | Cumulative_Bias: {row['Cumulative_Bias']:.4f} | Rolling_Corr: {row['Prob_Bias_Corr']:.4f}")

if __name__ == "__main__":
    kospi_csv = "/Users/jwlee/project/pred_model/pipeline/kospi/outputs/kospi_consensus_final.csv"
    sp500_csv = "/Users/jwlee/project/pred_model/pipeline/sp500/outputs/sp500_consensus_final.csv"
    
    # Thresholds are confirmed from viewers: KOSPI = 0.43, SP500 = 0.40
    analyze_asset("KOSPI", kospi_csv, threshold=0.43)
    analyze_asset("SP500", sp500_csv, threshold=0.40)
