import pandas as pd
import numpy as np

def analyze_f6_spread_bins():
    print("Loading datasets...")
    # Load SP500 model scores
    try:
        df = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)
    except FileNotFoundError:
        print("Error: output/SP500.csv not found.")
        return
        
    col1 = 'SP500_M1980_F6'
    col2 = 'SP500_M2000_F6'
    
    if col1 not in df.columns or col2 not in df.columns:
        print("Error: Missing F6 columns in SP500.csv")
        return
        
    # Load raw S&P 500 Close prices
    try:
        raw_df = pd.read_csv('datasets/^spx_d_1980.csv', index_col=0, parse_dates=True)
        # Drop timezone if any to ensure clean join
        if raw_df.index.tz is not None:
            raw_df.index = raw_df.index.tz_localize(None)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
            
        df = df.join(raw_df[['Close']], how='inner')
    except Exception as e:
        print(f"Error loading raw Close prices: {e}")
        return

    # Filter valid data
    valid_df = df[[col1, col2, 'Close']].dropna().copy()
    
    # Calculate Absolute Spread
    valid_df['Spread_Abs'] = (valid_df[col1] - valid_df[col2]).abs()
    
    # Calculate Future Return (e.g., 50 trading days ahead, approx 10 weeks)
    valid_df['Future_Return_%'] = (valid_df['Close'].shift(-50) - valid_df['Close']) / valid_df['Close'] * 100.0
    
    # Drop rows where future return couldn't be calculated (end of dataset)
    valid_df = valid_df.dropna(subset=['Future_Return_%'])
    
    # Define Bins for Spread_Abs
    bins = [0, 20, 40, 60, 80, 100]
    labels = ['0~20 (Agreed)', '20~40', '40~60', '60~80', '80~100 (Extreme Clash)']
    valid_df['Spread_Bin'] = pd.cut(valid_df['Spread_Abs'], bins=bins, labels=labels, include_lowest=True)
    
    # Group by Bins and calculate statistics
    stats = valid_df.groupby('Spread_Bin', observed=True)['Future_Return_%'].agg(
        Count='count',
        Avg_Return_Pct='mean',
        Median_Return_Pct='median',
        Max_Rise='max',
        Max_Drop='min'
    )
    
    # Calculate Win Rate (% of times return was > 0)
    def win_rate(x):
        if len(x) == 0: return 0
        return (x > 0).mean() * 100.0
        
    win_rates = valid_df.groupby('Spread_Bin', observed=True)['Future_Return_%'].apply(win_rate)
    stats['Win_Rate_%'] = win_rates
    
    # Format and print the result table
    print("\n==========================================================================")
    print(" S&P 500 Future Movement (50 Days Ahead) by F6_Spread Magnitude (Abs) ")
    print("==========================================================================")
    
    # Reorder columns for better reading
    stats = stats[['Count', 'Win_Rate_%', 'Avg_Return_Pct', 'Median_Return_Pct', 'Max_Rise', 'Max_Drop']]
    
    for idx, row in stats.iterrows():
        print(f"[{idx.ljust(22)}] | "
              f"Days: {int(row['Count']):>4} | "
              f"Win Rate: {row['Win_Rate_%']:>5.1f}% | "
              f"Avg Return: {row['Avg_Return_Pct']:>+6.2f}% | "
              f"Median: {row['Median_Return_Pct']:>+6.2f}% | "
              f"Extreme Range: [{row['Max_Drop']:>+6.2f}% to {row['Max_Rise']:>+6.2f}%]")
    
    print("==========================================================================")
    print("* Note: 'Future Return' is calculated as the actual S&P 500 price change 50 trading days (~10 weeks) after the signal.")

if __name__ == "__main__":
    analyze_f6_spread_bins()
