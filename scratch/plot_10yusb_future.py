import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

def plot_future():
    print("Loading 10YUSB data for future projection...")
    df = pd.read_csv('output/10YUSB.csv', index_col='Date', parse_dates=True)
    df = df.sort_index()
    
    # We want to plot from 2024 to the end of the dataset (2027)
    plot_df = df.loc['2024':]
    
    # Fill actual yield NaNs with last known value just for continuous plotting
    last_yield = plot_df['10YUSB_Close'].dropna().iloc[-1]
    last_yield_date = plot_df['10YUSB_Close'].last_valid_index()
    
    # The M2000 features
    f6 = plot_df['10YUSB_M2000_F6']
    f12 = plot_df['10YUSB_M2000_F12']
    
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [1.5, 1]}, sharex=True)
    
    # Top Plot: Actual Yield
    ax1.plot(plot_df.index, plot_df['10YUSB_Close'], color='#ff9999', linewidth=2, label='10Y US Treasury Yield (%)')
    ax1.axvline(last_yield_date, color='white', linestyle='--', alpha=0.5, label='Today (Future Projection Start)')
    
    ax1.set_title('10-Year US Treasury Yield: Future Trend Projection (M2000)', fontsize=18, fontweight='bold')
    ax1.set_ylabel('Yield (%)', fontsize=14)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.2)
    
    # Bottom Plot: Momentum Indicators (F6 and F12)
    # We use F6 (the trigger that achieved 0.5507 ROC-AUC) and F12 (the slow anchor)
    ax2.plot(plot_df.index, f6, color='cyan', linewidth=2, label='F6 Momentum Trigger (Leading Indicator)')
    ax2.plot(plot_df.index, f12, color='orange', linewidth=2, alpha=0.8, label='F12 Momentum Anchor')
    
    ax2.axvline(last_yield_date, color='white', linestyle='--', alpha=0.5)
    ax2.axhline(50, color='gray', linestyle=':', alpha=0.5, label='Neutral (50)')
    
    # Highlight the future zone
    ax2.axvspan(last_yield_date, plot_df.index[-1], color='cyan', alpha=0.1, label='Future Projected Zone')
    
    ax2.set_ylabel('Momentum Score (0-100)', fontsize=14)
    ax2.set_xlabel('Date', fontsize=14)
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.savefig('/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/10YUSB_Future_Trend.png')
    print(f"\nFuture projection plot generated up to {plot_df.index[-1].date()}.")
    print("Saved to 10YUSB_Future_Trend.png")

if __name__ == "__main__":
    plot_future()
