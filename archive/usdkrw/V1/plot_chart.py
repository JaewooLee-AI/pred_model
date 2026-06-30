import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('outputs/usdkrw_final_inference.csv')
df['Date'] = pd.to_datetime(df['Date'])

start_date = df['Date'].min()
end_date = df['Date'].max()

fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 15), gridspec_kw={'height_ratios': [2, 1, 1]})

# 1. Price and Regime
ax1.plot(df['Date'], df['USDKRW_Close'], color='black', linewidth=1.5, label='USDKRW Close')

for i in range(len(df) - 1):
    x1, x2 = df['Date'].iloc[i], df['Date'].iloc[i+1]
    final_sig = df['Primary_Signal'].iloc[i]
    if pd.isna(final_sig): continue
    
    is_bull = final_sig == 1
    is_future = pd.isna(df['USDKRW_Close'].iloc[i])
    
    color = 'lightcoral' if is_bull else 'lightblue'
    alpha = 0.4 if is_bull else 0.2
    hatch = '////' if is_future else 'none'
    ax1.axvspan(x1, x2, color=color, alpha=alpha, hatch=hatch, edgecolor='none')
    
red_patch = Patch(color='lightcoral', alpha=0.4, label='Bull/Up (Invest)')
blue_patch = Patch(color='lightblue', alpha=0.2, label='Neutral/Down (Cash)')
future_patch = Patch(facecolor='white', hatch='////', edgecolor='black', label='Future Unknown Data')

handles, labels = ax1.get_legend_handles_labels()
handles.extend([red_patch, blue_patch, future_patch])
ax1.legend(handles=handles)
ax1.set_title(f'USDKRW V1 (Dual Ensemble + Liquidity Shock) Prediction')
ax1.grid(True, alpha=0.3)
ax1.set_xlim(start_date, end_date)

# 2. Probability and Signals
ax2.plot(df['Date'], df['Global_Prob_Bull'], label='Global Model (M1980) Prob', color='gray', linewidth=1, alpha=0.5)
ax2.plot(df['Date'], df['Local_Prob_Bull'], label='Local Model (M2000) Prob', color='orange', linewidth=1, alpha=0.5)
ax2.plot(df['Date'], df['Final_Prob_Bull'], label='Final Blended Prob', color='red', linewidth=2)
ax2.axhline(0.5, color='black', linestyle='--')

ax2.set_title('Dual Ensemble Probability (Global vs Local)')
ax2.set_ylabel('Upward Probability')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_xlim(start_date, end_date)
ax2.set_ylim(-0.05, 1.05)

# 3. Liquidity & Volatility Features
ax3.plot(df['Date'], df['HMM_Prob_Shock'], label='HMM Liquidity Shock Prob', color='purple', linewidth=1.5)
ax3.bar(df['Date'], df['VOL_Acceleration'], label='Volatility Acceleration', color='orange', alpha=0.5)
ax3.axhline(0.5, color='gray', linestyle='--')
ax3.set_title('Liquidity Shock Indicators (HMM Regime & Vol Acceleration)')
ax3.legend()
ax3.grid(True, alpha=0.3)
ax3.set_xlim(start_date, end_date)

plt.tight_layout()
plt.savefig('outputs/USDKRW_V1_Prediction_Chart.png')
print("Chart generated.")
