import pandas as pd
import numpy as np

def analyze_f24_spread_derivative():
    # Load data
    try:
        df = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)
        raw_df = pd.read_csv('datasets/^spx_d_1980.csv', index_col=0, parse_dates=True)
        if raw_df.index.tz is not None: raw_df.index = raw_df.index.tz_localize(None)
        if df.index.tz is not None: df.index = df.index.tz_localize(None)
        df = df.join(raw_df[['Close']], how='inner')
    except Exception as e:
        print(f"Data Error: {e}")
        return

    # Using F24 models
    col1 = 'SP500_M1980_F24'
    col2 = 'SP500_M2000_F24'
    
    if col1 not in df.columns or col2 not in df.columns:
        print("Error: Missing F24 columns in dataset.")
        return
        
    valid_df = df[[col1, col2, 'Close']].dropna().copy()
    
    # 1. Calculate Absolute Spread
    valid_df['Spread_Abs'] = (valid_df[col1] - valid_df[col2]).abs()
    
    # 2. Calculate Derivative (Delta over 5 trading days = 1 week)
    valid_df['Spread_Derivative'] = valid_df['Spread_Abs'] - valid_df['Spread_Abs'].shift(5)
    
    # 3. Calculate Future Return (50 trading days ahead, same as F6/F12 to allow direct comparison)
    valid_df['Future_Return_%'] = (valid_df['Close'].shift(-50) - valid_df['Close']) / valid_df['Close'] * 100.0
    
    # Drop rows with NaNs caused by shifts
    valid_df = valid_df.dropna(subset=['Spread_Derivative', 'Future_Return_%'])
    
    # Define Bins for Derivative
    # Negative means spread is narrowing (agreeing). Positive means widening (clashing).
    bins = [-np.inf, -20, -5, 5, 20, np.inf]
    labels = [
        'Rapidly Narrowing (< -20)',
        'Slowly Narrowing (-20 to -5)',
        'Stable / Unchanged (-5 to 5)',
        'Slowly Widening (5 to 20)',
        'Rapidly Widening (> 20)'
    ]
    valid_df['Deriv_Bin'] = pd.cut(valid_df['Spread_Derivative'], bins=bins, labels=labels)
    
    # Group by Bins
    stats = valid_df.groupby('Deriv_Bin', observed=True)['Future_Return_%'].agg(
        Count='count',
        Avg_Return='mean',
        Median_Return='median'
    )
    
    # Calculate Win Rate
    def win_rate(x): return (x > 0).mean() * 100.0 if len(x) > 0 else 0
    stats['Win_Rate_%'] = valid_df.groupby('Deriv_Bin', observed=True)['Future_Return_%'].apply(win_rate)
    
    # Print Results
    print("\n===================================================================")
    print(" S&P 500 Future Movement by F24 Spread Derivative (Weekly Change) ")
    print("===================================================================")
    stats = stats[['Count', 'Win_Rate_%', 'Avg_Return', 'Median_Return']]
    
    for idx, row in stats.iterrows():
        print(f"[{idx.ljust(28)}] | "
              f"Days: {int(row['Count']):>4} | "
              f"Win Rate: {row['Win_Rate_%']:>5.1f}% | "
              f"Avg Return: {row['Avg_Return']:>+6.2f}%")
    print("===================================================================")
    print("* 'Derivative' > 0 means the spread is getting wider (models clashing).")
    print("* 'Derivative' < 0 means the spread is getting narrower (models agreeing).")

if __name__ == "__main__":
    analyze_f24_spread_derivative()
