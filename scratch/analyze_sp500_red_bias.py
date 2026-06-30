import os
import pandas as pd
import numpy as np

def calculate_biases(df, threshold=0.40, bias_window=12):
    df = df.copy()
    # Apply the newly modified Soft-thresholding formula
    df['Signal_Energy'] = df['Primary_Side'] * (df['Meta_Probability'] - threshold)
    df['Cumulative_Bias'] = df['Signal_Energy'].rolling(window=bias_window, min_periods=1).sum()
    return df

def analyze_red_bias_performance():
    csv_path = "/Users/jwlee/project/pred_model/pipeline/sp500/outputs/sp500_consensus_final.csv"
    if not os.path.exists(csv_path):
        print(f"Data not found at {csv_path}")
        return
        
    df = pd.read_csv(csv_path)
    df['Date'] = pd.to_datetime(df['Date'])
    df = calculate_biases(df)
    
    # Filter historical data (1995 to 2026-06-01)
    df_hist = df[df['Date'] < '2026-06-01'].copy()
    
    # Define forward returns (4 weeks and 12 weeks)
    df_hist['Fwd_Ret_4w'] = df_hist['SP500_Close'].shift(-4) / df_hist['SP500_Close'] - 1.0
    df_hist['Fwd_Ret_12w'] = df_hist['SP500_Close'].shift(-12) / df_hist['SP500_Close'] - 1.0
    
    # Calculate maximum drawdown (MDD) in the next 12 weeks
    mdds = []
    for idx in df_hist.index:
        if idx + 12 < len(df_hist):
            window_closes = df_hist.loc[idx:idx+12, 'SP500_Close']
            close_current = df_hist.loc[idx, 'SP500_Close']
            min_close = window_closes.min()
            mdd = (min_close - close_current) / close_current * 100
            mdds.append(mdd)
        else:
            mdds.append(np.nan)
    df_hist['Fwd_MDD_12w'] = mdds
    
    # Define bias brackets for analysis
    brackets = [
        ("Slightly Bearish [-0.5, 0.0)", -0.5, 0.0),
        ("Moderately Bearish [-1.0, -0.5)", -1.0, -0.5),
        ("Severely Bearish [< -1.0)", float('-inf'), -1.0),
        ("Neutral / Ground [0.0, +0.5)", 0.0, 0.5),
        ("Bullish / Strong [>= +0.5)", 0.5, float('inf'))
    ]
    
    print("\n[S&P 500 Cumulative Bias Bracket Analysis (1995-2026)]")
    print("=" * 90)
    for name, low, high in brackets:
        mask = (df_hist['Cumulative_Bias'] >= low) & (df_hist['Cumulative_Bias'] < high)
        sub_df = df_hist[mask]
        
        count = len(sub_df)
        if count == 0:
            print(f"{name}: No occurrences.")
            continue
            
        prob_down_4w = (sub_df['Fwd_Ret_4w'] < 0).mean() * 100
        prob_down_12w = (sub_df['Fwd_Ret_12w'] < 0).mean() * 100
        
        avg_ret_4w = sub_df['Fwd_Ret_4w'].mean() * 100
        avg_ret_12w = sub_df['Fwd_Ret_12w'].mean() * 100
        avg_mdd_12w = sub_df['Fwd_MDD_12w'].mean()
        min_mdd_12w = sub_df['Fwd_MDD_12w'].min()
        
        print(f"{name}:")
        print(f"  Occurrences: {count} weeks ({count/len(df_hist)*100:.1f}%)")
        print(f"  4-Week Forward: Down Prob: {prob_down_4w:.2f}% | Avg Return: {avg_ret_4w:.2f}%")
        print(f"  12-Week Forward: Down Prob: {prob_down_12w:.2f}% | Avg Return: {avg_ret_12w:.2f}%")
        print(f"  12-Week Forward Drawdown: Avg Max Decline: {avg_mdd_12w:.2f}% | Extreme Decline (MDD): {min_mdd_12w:.2f}%")
        print("-" * 90)

    # Let's inspect the specific behavior around March 2020 (Covid)
    covid_df = df[df['Date'].between('2020-01-15', '2020-04-15')].copy()
    print("\n[Covid 2020 Core Window Data]")
    print(covid_df[['Date', 'SP500_Close', 'Meta_Probability', 'Primary_Side', 'Cumulative_Bias']])
    
if __name__ == "__main__":
    analyze_red_bias_performance()
