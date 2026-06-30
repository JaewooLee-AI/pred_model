import pandas as pd
import numpy as np

# Load the SP500 inference data
df = pd.read_csv('/Users/jwlee/project/pred_model/SP500/V12/outputs/sp500_v12_final_inference.csv')

# The future section is the last 52 rows (assuming 1 year future projection)
# Let's dynamically find the future section: where Primary_Target is NaN, or just the last 52 rows.
# Actually, the user specifically asked for the "future section" (미래 구간).
# Let's take the last 52 rows.
future_len = 52
future_df = df.tail(future_len)
future_prob = future_df['Meta_Prob'].values

historical_df = df.iloc[:-future_len].dropna(subset=['Meta_Prob'])
hist_prob = historical_df['Meta_Prob'].values
dates = historical_df['Date'].values

correlations = []

# Sliding window
for i in range(len(hist_prob) - future_len + 1):
    window = hist_prob[i:i+future_len]
    # Calculate Pearson correlation
    # handle standard deviation == 0
    if np.std(window) == 0 or np.std(future_prob) == 0:
        corr = 0
    else:
        corr = np.corrcoef(window, future_prob)[0, 1]
    
    correlations.append({
        'start_date': dates[i],
        'end_date': dates[i + future_len - 1],
        'correlation': corr
    })

# Sort by highest correlation
corr_df = pd.DataFrame(correlations).sort_values('correlation', ascending=False)
print("--- Top 5 most similar historical periods (based on Meta_Prob shape) ---")
print(corr_df.head(5).to_string(index=False))

print("\n--- Bottom 3 (most opposite) historical periods ---")
print(corr_df.tail(3).to_string(index=False))

