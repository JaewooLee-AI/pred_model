import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

def render_comparison():
    print("--- Rendering XGB vs LSTM Sandbox Comparison ---")
    
    lstm_file = 'docs/SP500_M2000.csv'
    xgb_file = 'scratch/TEST_XGB_M2000.csv'
    
    if not os.path.exists(lstm_file) or not os.path.exists(xgb_file):
        print("Required files not found. Wait for XGB run to finish.")
        return
        
    # Load Data
    lstm_df = pd.read_csv(lstm_file, index_col='Date', parse_dates=True)
    xgb_df = pd.read_csv(xgb_file, index_col='Date', parse_dates=True)
    
    # Merge on date
    df = lstm_df[['SP500_M2000_F12', 'SP500_M2000_F24']].join(xgb_df, how='inner')
    
    # Focus on the most turbulent recent history to clearly see differences
    plot_df = df[df.index >= '2018-01-01'].copy()
    
    # Plotting
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10))
    
    # === Panel 1: F12 Comparison ===
    ax1.plot(plot_df.index, plot_df['SP500_M2000_F12'], color='cyan', alpha=0.7, label='Legacy LSTM (F12)', linewidth=2)
    ax1.plot(plot_df.index, plot_df['XGB_F12'], color='orange', alpha=0.9, linestyle='--', label='Ultra-Fast XGB (F12)', linewidth=2)
    
    ax1.set_title("F12 (12-Week) Price Forecast Engine Comparison (M2000)", fontsize=16, color='white', pad=15)
    ax1.set_ylabel("Bullish Probability Score", fontsize=12)
    ax1.legend(loc='lower left')
    ax1.grid(True, alpha=0.2)
    
    # === Panel 2: F24 Comparison ===
    ax2.plot(plot_df.index, plot_df['SP500_M2000_F24'], color='cyan', alpha=0.7, label='Legacy LSTM (F24)', linewidth=2)
    ax2.plot(plot_df.index, plot_df['XGB_F24'], color='orange', alpha=0.9, linestyle='--', label='Ultra-Fast XGB (F24)', linewidth=2)
    
    ax2.set_title("F24 (24-Week) Price Forecast Engine Comparison (M2000)", fontsize=16, color='white', pad=15)
    ax2.set_ylabel("Bullish Probability Score", fontsize=12)
    ax2.legend(loc='lower left')
    ax2.grid(True, alpha=0.2)
    
    for ax in [ax1, ax2]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.YearLocator())
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        ax.axhline(50, color='gray', linestyle=':', alpha=0.5)
        
    plt.tight_layout()
    out_img = 'XGB_vs_LSTM_Comparison.png'
    plt.savefig(out_img, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    
    print(f"SUCCESS: Comparison chart rendered to {out_img}")

if __name__ == '__main__':
    render_comparison()
