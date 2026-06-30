import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

# Set style for a beautiful premium financial plot
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(12, 6.5), dpi=300)

# Load data
df = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)
start_date = '2026-06-01'
end_date = '2027-05-31'
period_df = df.loc[start_date:end_date]

# Plot M1980 lines with harmonious vibrant colors
# F6: neon cyan, F12: vibrant purple, F24: neon pink
ax.plot(period_df.index, period_df['SP500_M1980_F6'], color='#00f2fe', label='F6 (Short-term Momentum)', linewidth=2, alpha=0.9)
ax.plot(period_df.index, period_df['SP500_M1980_F12'], color='#b92b27', label='F12 (Medium-term Momentum)', linewidth=2.2, alpha=0.9)
ax.plot(period_df.index, period_df['SP500_M1980_F24'], color='#ffd200', label='F24 (Long-term Momentum)', linewidth=2.5, alpha=0.9)

# Highlights / Background shading for phases
# Phase 1: June 2026 to mid-Sep 2026 (Bull Market)
ax.axvspan(pd.to_datetime('2026-06-01'), pd.to_datetime('2026-09-08'), color='#2ecc71', alpha=0.1, label='1. Strong Bull Phase')

# Phase 2: Mid-Sep 2026 to Dec 2026 (Decline / Bear Phase)
ax.axvspan(pd.to_datetime('2026-09-08'), pd.to_datetime('2027-01-04'), color='#e74c3c', alpha=0.1, label='2. Bear / Correction Phase')

# Phase 3: Jan 2027 to March 2027 (False Breakout / Consolidation)
ax.axvspan(pd.to_datetime('2027-01-04'), pd.to_datetime('2027-04-10'), color='#f1c40f', alpha=0.08, label='3. Volatile Consolidation')

# Phase 4: April 2027 to May 2027 (Bullish Reversal)
ax.axvspan(pd.to_datetime('2027-04-10'), pd.to_datetime('2027-05-15'), color='#00f2fe', alpha=0.12, label='4. Bullish Reversal')

# Labels and Styling
ax.set_title('S&P 500 Trend Prediction (M1980 Model)\nForecast Period: June 2026 - May 2027', fontsize=16, fontweight='bold', color='#ffffff', pad=20)
ax.set_ylabel('Upward Momentum Score (%)', fontsize=12, labelpad=10)
ax.set_xlabel('Prediction Date (E_DATE)', fontsize=12, labelpad=10)

ax.set_ylim(-5, 105)
ax.grid(True, color='#444444', linestyle='--', alpha=0.5)

# Customize legend
ax.legend(loc='lower left', framealpha=0.2, facecolor='#222222', edgecolor='#666666', fontsize=10)

# Beautiful border and spines
for spine in ax.spines.values():
    spine.set_color('#444444')

# Save to artifacts directory
artifact_dir = '/Users/jwlee/.gemini/antigravity/brain/a66ef35c-9936-4782-8010-ba4b19924680'
os.makedirs(artifact_dir, exist_ok=True)
save_path = os.path.join(artifact_dir, 'future_trend_june2026_may2027.png')

plt.tight_layout()
plt.savefig(save_path, facecolor='#111111', bbox_inches='tight')
print(f"Chart saved successfully to {save_path}")
