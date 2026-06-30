import pandas as pd
import numpy as np

def analyze_diff_periods():
    # Load SP500 master file
    filepath = 'output/SP500.csv'
    try:
        df = pd.read_csv(filepath, index_col='Date', parse_dates=True)
    except FileNotFoundError:
        print(f"Error: Cannot find {filepath}")
        return

    col1 = 'SP500_M1980_F6'
    col2 = 'SP500_M2000_F6'
    
    # Load raw data for Close prices
    try:
        raw_df = pd.read_csv('datasets/^spx_d_1980.csv', index_col=0, parse_dates=True)
        df = df.join(raw_df[['Close']], how='inner')
    except Exception as e:
        print(f"Error loading raw data: {e}")
        return
    
    # Drop NaNs to only compare intersecting data points
    valid_df = df[[col1, col2, 'Close']].dropna()
    valid_df['Diff'] = (valid_df[col1] - valid_df[col2]).abs()
    
    # Filter where difference is strictly greater than 20 points
    diff_df = valid_df[valid_df['Diff'] > 20].copy()
    
    if diff_df.empty:
        print("No periods found with difference > 20 points.")
        return
        
    # To group consecutive dates into episodes, we can look at time gaps
    diff_df['Days_Since_Last'] = diff_df.index.to_series().diff().dt.days
    # If gap is more than 14 days, consider it a new episode
    diff_df['Episode'] = (diff_df['Days_Since_Last'] > 14).cumsum()
    diff_df.loc[diff_df.index[0], 'Episode'] = 0 # first one
    
    print("==================================================")
    print(" 5% DISCREPANCY EPISODES (M1980_F6 vs M2000_F6) ")
    print("==================================================")
    print(f"Total discrepancy days: {len(diff_df)}\n")
    
    episodes = diff_df.groupby('Episode')
    
    for ep, group in episodes:
        start_date = group.index.min()
        end_date = group.index.max()
        
        # Determine the context around this episode (look 10 days before and 30 days after)
        try:
            start_idx = df.index.get_indexer([start_date], method='nearest')[0]
            end_idx = df.index.get_indexer([end_date], method='nearest')[0]
            
            # 10 days before start, 20 days (approx 1 month) after end
            context_start = df.index[max(0, start_idx - 10)]
            context_end = df.index[min(len(df)-1, end_idx + 20)]
            
            start_price = df.loc[context_start, 'Close']
            end_price = df.loc[context_end, 'Close']
            
            price_change_pct = ((end_price - start_price) / start_price) * 100
            
            max_diff = group['Diff'].max()
            m1980_avg = group[col1].mean()
            m2000_avg = group[col2].mean()
            
            winner = "M1980 (Bullish)" if m1980_avg > m2000_avg else "M2000 (Bullish)"
            if m1980_avg < 50 and m2000_avg < 50:
                winner = "Both Bearish, but diff intensity"
                
            print(f"Episode {ep+1}: {start_date.strftime('%Y-%m-%d')} ~ {end_date.strftime('%Y-%m-%d')}")
            print(f" - Max Score Diff: {max_diff:.1f} pts")
            print(f" - Avg M1980 Score: {m1980_avg:.1f} | Avg M2000 Score: {m2000_avg:.1f}")
            print(f" - Market Movement (Context {context_start.strftime('%Y-%m-%d')} to {context_end.strftime('%Y-%m-%d')}): {price_change_pct:+.2f}%")
            print("-" * 50)
            
        except Exception as e:
            pass

    print("==================================================")

if __name__ == "__main__":
    analyze_diff_periods()
