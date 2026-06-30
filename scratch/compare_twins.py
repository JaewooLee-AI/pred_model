import pandas as pd
import numpy as np

# Load V13 inference results
df = pd.read_csv('/Users/jwlee/project/pred_model/SP500/V13_No_F6/outputs/sp500_v12_final_inference.csv')
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

# Period A: 2010-06-01 to 2011-06-01
period_a = df[(df['Date'] >= '2010-06-01') & (df['Date'] <= '2011-06-01')].copy()

# Period B: 2026-03-01 to 2027-03-01
period_b = df[(df['Date'] >= '2026-03-01') & (df['Date'] <= '2027-03-01')].copy()

print("==== Period A: 2010-06-01 to 2011-06-01 ====")
if not period_a.empty:
    print(period_a[['Date', 'SP500_Close', 'Final_Signal', 'Primary_Target', 'Engine_Score']].head(15).to_string(index=False))
    print("...")
    print(f"Total Weeks: {len(period_a)}")
    print(f"Final_Signal Dist: Bull={len(period_a[period_a['Final_Signal']==1])}, Bear={len(period_a[period_a['Final_Signal']==0])}")
else:
    print("No data found for Period A")

print("\n==== Period B: 2026-03-01 to 2027-03-01 ====")
if not period_b.empty:
    print(period_b[['Date', 'SP500_Close', 'Final_Signal', 'Primary_Target', 'Engine_Score']].head(15).to_string(index=False))
    print("...")
    print(f"Total Weeks: {len(period_b)}")
    print(f"Final_Signal Dist: Bull={len(period_b[period_b['Final_Signal']==1])}, Bear={len(period_b[period_b['Final_Signal']==0])}")
else:
    print("No data found for Period B")

# Let's also check F12/F24 behavior in the V13 features file if we can
try:
    feat_df = pd.read_csv('/Users/jwlee/project/pred_model/SP500/V13_No_F6/outputs/2_sp500_v12_features.csv')
    feat_df['Date'] = pd.to_datetime(feat_df['Date'])
    
    fa = feat_df[(feat_df['Date'] >= '2010-06-01') & (feat_df['Date'] <= '2010-12-01')].copy()
    fb = feat_df[(feat_df['Date'] >= '2026-03-01') & (feat_df['Date'] <= '2026-09-01')].copy()
    
    print("\n==== Feature Snapshot A: Mid 2010 ====")
    print(fa[['Date', 'F12_10T_Mean', 'F24_10T_Mean']].head(5).to_string(index=False))
    
    print("\n==== Feature Snapshot B: Mid 2026 ====")
    print(fb[['Date', 'F12_10T_Mean', 'F24_10T_Mean']].head(5).to_string(index=False))
except Exception as e:
    print("Could not load features:", e)
