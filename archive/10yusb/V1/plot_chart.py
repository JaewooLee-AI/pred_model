import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import warnings
warnings.filterwarnings('ignore')

df = pd.read_csv('outputs/10yusb_v1_final_inference.csv')
df['Date'] = pd.to_datetime(df['Date'])

start_date = df['Date'].min()
end_date = df['Date'].max()

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12), gridspec_kw={'height_ratios': [2, 1.5]})

# 1. Price and Regime
ax1.plot(df['Date'], df['10YUSB_Close'], color='black', linewidth=1.5, label='10YUSB Close')

for i in range(len(df) - 1):
    x1, x2 = df['Date'].iloc[i], df['Date'].iloc[i+1]
    final_sig = df['Final_Signal'].iloc[i]
    if pd.isna(final_sig): continue
    
    is_bull = final_sig == 1
    is_future = pd.isna(df['10YUSB_Close'].iloc[i])
    
    color = 'lightgreen' if is_bull else 'lightgray'
    alpha = 0.4 if is_bull else 0.2
    hatch = '////' if is_future else 'none'
    ax1.axvspan(x1, x2, color=color, alpha=alpha, hatch=hatch, edgecolor='none')
    
green_patch = Patch(color='lightgreen', alpha=0.4, label='Bull (Invest)')
gray_patch = Patch(color='lightgray', alpha=0.2, label='Neutral/Bear (Cash)')
future_patch = Patch(facecolor='white', hatch='////', edgecolor='black', label='Future Unknown Data')

handles, labels = ax1.get_legend_handles_labels()
handles.extend([green_patch, gray_patch, future_patch])
ax1.legend(handles=handles)
ax1.set_title(f'10YUSB V10 (Hybrid + Meta-Labeling) Prediction')
ax1.set_yscale('log')
ax1.grid(True, alpha=0.3)
ax1.set_xlim(start_date, end_date)

# 2. Probability and Signals
ax2.plot(df['Date'], df['Primary_Prob_Bull'], label='1st Model Bull Prob (XGBoost)', color='blue', linewidth=1.5, alpha=0.7)
ax2.plot(df['Date'], df['Meta_Prob'], label='2nd Meta Model Confidence (RF)', color='purple', linewidth=2)
ax2.axhline(0.5, color='gray', linestyle='--')

ax2.set_title('Primary Probability vs Meta-Labeling Confidence')
ax2.set_ylabel('Probability')
ax2.legend()
ax2.grid(True, alpha=0.3)
ax2.set_xlim(start_date, end_date)
ax2.set_ylim(-0.05, 1.05)

plt.tight_layout()
plt.savefig('outputs/10YUSB_V1_Prediction_Chart.png')
print("Chart generated.")
