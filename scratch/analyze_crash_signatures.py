import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

def main():
    # Load dataset containing all macro features and AI targets
    df = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)
    
    # Determine correct price column
    close_col = 'Close' if 'Close' in df.columns else 'SP500_Close'
    if close_col not in df.columns:
        print("Price column not found. Available:", df.columns[:10])
        return

    # 1. Define Mega Crash Label
    # Look ahead 20 trading days (approx 4 weeks). If max drawdown exceeds 10%, it's a crash precursor.
    future_min = df[close_col].rolling(window=20, min_periods=1).min().shift(-20)
    df['Future_Drawdown'] = (future_min - df[close_col]) / df[close_col]
    df['Crash_Label'] = (df['Future_Drawdown'] <= -0.10).astype(int)
    
    total_days = len(df)
    crash_days = df['Crash_Label'].sum()
    print("==========================================================")
    print("           SP500 CRASH SIGNATURE MINER V1.0               ")
    print("==========================================================")
    print(f"Total Trading Days : {total_days}")
    print(f"Crash Precursor Days: {crash_days} ({crash_days/total_days*100:.1f}%)")
    print("Target Def: -10% drop within next 20 days")
    print("==========================================================")
    
    # 2. Extract Macro Features
    ignore_cols = [close_col, 'Future_Drawdown', 'Crash_Label', 'Best_Score', 'Blend_Score', 'Score', 'Target_Direction', 'Target_Score']
    features = [c for c in df.columns if c not in ignore_cols and df[c].dtype in ['float64', 'int64']]
    
    # 3. Statistical Testing (Crash vs Normal)
    results = []
    crash_df = df[df['Crash_Label'] == 1]
    normal_df = df[df['Crash_Label'] == 0]
    
    for f in features:
        c_vals = crash_df[f].dropna()
        n_vals = normal_df[f].dropna()
        if len(c_vals) < 10 or len(n_vals) < 10:
            continue
            
        c_mean, n_mean = c_vals.mean(), n_vals.mean()
        c_std, n_std = c_vals.std(), n_vals.std()
        
        # Cohen's d (Effect Size)
        # Represents how many standard deviations the Crash mean is separated from Normal mean
        pooled_var = ((len(c_vals)-1)*(c_std**2) + (len(n_vals)-1)*(n_std**2)) / (len(c_vals)+len(n_vals)-2)
        s = np.sqrt(pooled_var)
        d = (c_mean - n_mean) / (s + 1e-8)
        
        t_stat, p_val = stats.ttest_ind(c_vals, n_vals, equal_var=False)
        
        results.append({
            'Feature': f,
            'Crash_Mean': round(c_mean, 4),
            'Normal_Mean': round(n_mean, 4),
            'Effect_Size_Abs': round(abs(d), 4),
            'Direction': 'Higher in Crash' if d > 0 else 'Lower in Crash',
            'P_Value': p_val
        })
        
    res_df = pd.DataFrame(results).sort_values(by='Effect_Size_Abs', ascending=False)
    
    # Print Top 15
    print("\n[ Top 15 Macro Features Preceding Mega Crashes ]")
    print(res_df.head(15).to_string(index=False))
    
    # Visualizing the Top 15
    top15 = res_df.head(15)
    plt.figure(figsize=(12, 7))
    bars = plt.barh(top15['Feature'][::-1], top15['Effect_Size_Abs'][::-1], color='crimson')
    plt.title('Crash Signature: Top 15 Macro Features by Effect Size (Crash vs Normal)', fontweight='bold')
    plt.xlabel('Effect Size (Cohen\'s d - Absolute)')
    
    # Add direction labels
    for bar, dir_text in zip(bars, top15['Direction'][::-1]):
        plt.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height()/2, 
                 dir_text, va='center', fontsize=9)
                 
    plt.tight_layout()
    chart_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/SP500_Crash_Signatures.png'
    plt.savefig(chart_path, facecolor='white', dpi=150)
    print(f"\nSaved Signature Chart to: {chart_path}")

if __name__ == '__main__':
    main()
