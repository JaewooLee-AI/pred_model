import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)
df['SP500_Close'] = df['SP500_Close'].ffill()

features = ['SP500_M1980_F6', 'SP500_M1980_F12', 'SP500_M1980_F24']
df['Ensemble_Avg'] = df[features].mean(axis=1)

# Determine data frequency
time_diff = df.index.to_series().diff().mode()[0]
days = time_diff.days
if days >= 5 and days <= 7:
    period = 4 # 4 weeks
elif days == 1:
    period = 20 # 4 weeks (20 trading days)
else:
    period = 4

# Calculate Acceleration (Change over ~1 month)
df['Ensemble_Accel'] = df['Ensemble_Avg'].diff(periods=period)
df['F6_Accel'] = df['SP500_M1980_F6'].diff(periods=period)

future_mask = (df.index >= '2026-06-01') & (df.index <= '2027-05-31')
future_df = df.loc[future_mask].copy()

# Plot Acceleration
plt.style.use('dark_background')
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10), dpi=300, sharex=True)

# Top subplot: Ensemble Score
ax1.plot(future_df.index, future_df['Ensemble_Avg'], color='#ffffff', linewidth=2.5, label='Ensemble Score (Velocity)')
ax1.set_title('S&P 500 Momentum Velocity & Acceleration (June 2026 - May 2027)', fontsize=16, fontweight='bold')
ax1.set_ylabel('Ensemble Score (0-100)', fontsize=12)
ax1.axhline(60, color='yellow', linestyle=':', alpha=0.7)
ax1.axhline(50, color='gray', linestyle=':', alpha=0.7)
ax1.legend(loc='upper right')

# Bottom subplot: Acceleration
ax2.bar(future_df.index, future_df['Ensemble_Accel'], width=days*0.8, color=np.where(future_df['Ensemble_Accel'] > 0, '#55ff55', '#ff5555'), alpha=0.8, label='Acceleration (4-week change)')
# Add a smoothed trend line for acceleration
smoothed_accel = future_df['Ensemble_Accel'].rolling(window=3, min_periods=1).mean()
ax2.plot(future_df.index, smoothed_accel, color='yellow', linewidth=2, label='Accel Trend (Smoothed)')
ax2.axhline(0, color='white', linewidth=1)
ax2.set_ylabel('Acceleration\n(Score Change)', fontsize=12)
ax2.legend(loc='upper right')

fig.tight_layout()
fig.savefig('/Users/jwlee/.gemini/antigravity/brain/a66ef35c-9936-4782-8010-ba4b19924680/sp500_acceleration.png', bbox_inches='tight')

# Print summary
print("=== Future Acceleration Monthly Summary ===")
print(future_df[['Ensemble_Avg', 'Ensemble_Accel']].resample('ME').mean())
