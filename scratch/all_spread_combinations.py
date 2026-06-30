import pandas as pd
import numpy as np

def analyze_all_spread_combinations():
    try:
        df = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)
        raw_df = pd.read_csv('datasets/^spx_d_1980.csv', index_col=0, parse_dates=True)
        if raw_df.index.tz is not None: raw_df.index = raw_df.index.tz_localize(None)
        if df.index.tz is not None: df.index = df.index.tz_localize(None)
        df = df.join(raw_df[['Close']], how='inner')
    except Exception as e:
        print(f"Data Error: {e}")
        return

    combinations = [
        ('SP500_M1980_F6', 'SP500_M2000_F6', 'F6_Era_Clash (80_F6 vs 00_F6)'),
        ('SP500_M1980_F12', 'SP500_M2000_F12', 'F12_Era_Clash (80_F12 vs 00_F12)'),
        ('SP500_M1980_F24', 'SP500_M2000_F24', 'F24_Era_Clash (80_F24 vs 00_F24)'),
        ('SP500_M1980_F12', 'SP500_M1980_F24', '1980_Yield_Curve (80_F12 vs 80_F24)'),
        ('SP500_M2000_F12', 'SP500_M2000_F24', '2000_Yield_Curve (00_F12 vs 00_F24)'),
        ('SP500_M1980_F12', 'SP500_M2000_F24', 'Cross_A (80_F12 vs 00_F24)'),
        ('SP500_M2000_F12', 'SP500_M1980_F24', 'Cross_B (00_F12 vs 80_F24)'),
    ]

    bins = [-np.inf, -20, -5, 5, 20, np.inf]
    labels = ['Narrowing_Fast', 'Narrowing_Slow', 'Stable', 'Widening_Slow', 'Widening_Fast']
    
    results = []

    for col1, col2, name in combinations:
        if col1 not in df.columns or col2 not in df.columns:
            continue
            
        valid_df = df[[col1, col2, 'Close']].dropna().copy()
        valid_df['Spread_Abs'] = (valid_df[col1] - valid_df[col2]).abs()
        valid_df['Spread_Derivative'] = valid_df['Spread_Abs'] - valid_df['Spread_Abs'].shift(5)
        valid_df['Future_Return_%'] = (valid_df['Close'].shift(-50) - valid_df['Close']) / valid_df['Close'] * 100.0
        valid_df = valid_df.dropna(subset=['Spread_Derivative', 'Future_Return_%'])
        
        valid_df['Deriv_Bin'] = pd.cut(valid_df['Spread_Derivative'], bins=bins, labels=labels)
        
        def win_rate(x): return (x > 0).mean() * 100.0 if len(x) > 0 else 0
        
        stats = valid_df.groupby('Deriv_Bin', observed=True)['Future_Return_%'].agg(['count', 'mean'])
        wr = valid_df.groupby('Deriv_Bin', observed=True)['Future_Return_%'].apply(win_rate)
        
        stats['win_rate'] = wr
        stats['name'] = name
        
        results.append(stats)

    # Print summary
    print("\n==========================================================================================")
    print(" S&P 500: ALL 7 SPREAD COMBINATIONS DERIVATIVE ANALYSIS (Win Rate % / Avg Return %) ")
    print("==========================================================================================")
    
    for stat_df in results:
        name = stat_df['name'].iloc[0]
        print(f"\n[{name}]")
        for idx, row in stat_df.iterrows():
            if idx == 'name': continue
            print(f" - {str(idx).ljust(15)}: Win {row['win_rate']:>5.1f}% | Avg {row['mean']:>+6.2f}% | (N={int(row['count'])})")

if __name__ == "__main__":
    analyze_all_spread_combinations()
