import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def plot_multi_vol():
    input_file = 'output/SP500.csv'
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return
        
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    
    # Target Plotting Range: 2024-10-01 to Today (2026-06-01)
    # Start slightly earlier to allow rolling windows to calculate
    start_date = pd.to_datetime('2024-10-01')
    end_date = pd.to_datetime('2026-06-01')
    mask = (df.index >= start_date) & (df.index <= end_date)
    df_plot = df[mask].copy()
    
    if len(df_plot) == 0:
        print("Error: No data in this range.")
        return
        
    # Calculate Weekly Returns
    df_plot['Weekly_Return'] = df_plot['SP500_Close'].pct_change()
    
    # Calculate Annualized Rolling Volatility (using roughly sqrt(52) for weekly data)
    # User's VOL is usually scaled to typical VIX ranges (10~40)
    df_plot['VOL_4W'] = df_plot['Weekly_Return'].rolling(window=4).std() * np.sqrt(52) * 100
    df_plot['VOL_8W'] = df_plot['Weekly_Return'].rolling(window=8).std() * np.sqrt(52) * 100
    df_plot['VOL_12W'] = df_plot['SP500_VOL_12_Close'] # Using the existing 12W Vol for consistency
    
    # Filter only 2025-01-01 to Present for the final plot
    plot_mask = (df_plot.index >= pd.to_datetime('2025-01-01')) & (df_plot.index <= end_date)
    final_plot = df_plot[plot_mask]
    
    plt.style.use('dark_background')
    fig, axes = plt.subplots(2, 1, figsize=(16, 12), gridspec_kw={'height_ratios': [1, 2]}, sharex=True)
    
    # ---------------------------------------------------------
    # PANEL 1: Actual Price & The Iran War Event
    # ---------------------------------------------------------
    ax1 = axes[0]
    ax1.plot(final_plot.index, final_plot['SP500_Close'], color='white', linewidth=3, label='S&P 500 Close Price')
    
    # Mark the March 2026 drop
    iran_war_date = pd.to_datetime('2026-03-01')
    ax1.axvline(iran_war_date, color='red', linestyle='--', alpha=0.7)
    ax1.text(iran_war_date, ax1.get_ylim()[1]*0.95, '  Iran War\n  Crash', color='red', fontweight='bold')
    
    ax1.set_title('Panel 1: Actual S&P 500 Price (2025.01 - 2026.06)', color='white', fontsize=14)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.2)
    
    # ---------------------------------------------------------
    # PANEL 2: 4W vs 8W vs 12W Volatility
    # ---------------------------------------------------------
    ax2 = axes[1]
    
    ax2.plot(final_plot.index, final_plot['VOL_12W'], color='gray', linewidth=2, linestyle=':', label='12-Week VOL (Too Slow)')
    ax2.plot(final_plot.index, final_plot['VOL_8W'], color='orange', linewidth=2, linestyle='--', label='8-Week VOL (Medium)')
    ax2.plot(final_plot.index, final_plot['VOL_4W'], color='cyan', linewidth=3, label='4-Week VOL (Highly Sensitive)')
    
    ax2.axvline(iran_war_date, color='red', linestyle='--', alpha=0.7)
    ax2.axhline(18, color='red', linestyle='-', alpha=0.3, label='Danger Threshold (18)')
    
    # Fill danger zones for 4W Volatility
    ax2.fill_between(final_plot.index, 0, 100, where=(final_plot['VOL_4W'] >= 18), color='cyan', alpha=0.1, label='4W VOL Danger Zone')
    
    ax2.set_title('Panel 2: Volatility Sensitivity Comparison (4W vs 8W vs 12W)', color='cyan', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Annualized Volatility (%)')
    ax2.set_ylim(0, max(final_plot[['VOL_4W', 'VOL_8W', 'VOL_12W']].max().max() * 1.2, 35))
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.2)
    
    plt.tight_layout()
    output_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/Multi_Volatility_Comparison.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Successfully generated Volatility Comparison: {output_path}")

if __name__ == '__main__':
    plot_multi_vol()
