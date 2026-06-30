import pandas as pd
import matplotlib.pyplot as plt

df_1980 = pd.read_csv('docs/SP500_M1980.csv', index_col='Date', parse_dates=True)
df_2000 = pd.read_csv('docs/SP500_M2000.csv', index_col='Date', parse_dates=True)

df = df_1980.join(df_2000.drop(columns=['SP500_Close'], errors='ignore'), how='outer')
df = df.sort_index()

# Calculate Spread
df['Spread_1980'] = df['SP500_M1980_F24'] - df['SP500_M1980_F12']
df['Spread_1980_MA4'] = df['Spread_1980'].rolling(4).mean()

# Focus on 2026-05 to 2027-05 (The Future Prediction Window)
future_df = df.loc['2026-05-01':'2027-05-31']

print("=== M1980 Predictions (Spread) Future Window June 2026 - May 2027 ===")
all_future_df = df.loc['2026-06-01':'2027-05-31']
print(all_future_df[['SP500_M1980_F24', 'SP500_M1980_F12', 'Spread_1980', 'Spread_1980_MA4']])

# Save plot for future window
plt.figure(figsize=(10, 5))
plt.plot(future_df.index, future_df['Spread_1980_MA4'], marker='o', color='red', label='M1980 Spread MA4 (Trend Signal)')
plt.axhline(0, color='black', linestyle='--', label='Crash Boundary (Spread = 0)')
plt.axvspan(pd.to_datetime('2026-09-15'), pd.to_datetime('2026-11-15'), color='gray', alpha=0.3, label='Oct 2026 Danger Zone')
plt.title('Future Prediction Signal (May 2026 - May 2027)')
plt.xlabel('Prediction Date (E_DATE)')
plt.ylabel('Spread MA4 (Negative = Downtrend)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('/Users/jwlee/.gemini/antigravity/brain/a66ef35c-9936-4782-8010-ba4b19924680/assets/future_prediction.png')
