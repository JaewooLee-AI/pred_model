import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.dates import DateFormatter, YearLocator

def plot_sp500_vol4_f6():
    input_file = 'output/SP500.csv'
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return
        
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    
    # We want to plot from 2010 to Present/Future to see the long-term momentum shifts clearly
    start_date = pd.to_datetime('2010-01-01')
    mask = (df.index >= start_date)
    df_plot = df[mask].copy()
    
    col_score = 'SP500_VOL4_M1980_F6'
    
    if col_score not in df_plot.columns:
        print(f"Error: Column {col_score} not found in {input_file}.")
        return
        
    # Drop rows where Score is completely missing (but keep future dates that have scores but no prices yet)
    df_plot.dropna(subset=[col_score], inplace=True)
    
    # Fill missing prices for future dates using the last known price to keep the line continuous
    df_plot['SP500_Close'] = df_plot['SP500_Close'].ffill()
    
    # ---------------------------------------------------------
    # PLOTTING
    # ---------------------------------------------------------
    plt.style.use('dark_background')
    fig, ax1 = plt.subplots(figsize=(18, 10))
    
    # Price
    ax1.plot(df_plot.index, df_plot['SP500_Close'], color='white', alpha=0.5, linewidth=2, label='S&P 500 Price')
    ax1.set_ylabel('S&P 500 Index', color='white', fontsize=14)
    ax1.set_yscale('log') # Log scale is better for long term index
    
    # Score
    ax2 = ax1.twinx()
    
    # Smooth the score slightly (4-week MA) to filter out extreme weekly noise, but keep it responsive
    smoothed_score = df_plot[col_score].rolling(window=4, min_periods=1).mean()
    
    ax2.plot(df_plot.index, smoothed_score, color='cyan', linewidth=2, label='VOL_4 Momentum (F6, Smoothed)')
    ax2.plot(df_plot.index, df_plot[col_score], color='lime', alpha=0.3, linewidth=1, label='Raw F6 Score')
    
    # Horizontal reference lines
    ax2.axhline(50, color='gray', linestyle='--', alpha=0.7)
    ax2.axhline(80, color='red', linestyle=':', alpha=0.7, label='Overbought (Melt-up Phase)')
    ax2.axhline(20, color='blue', linestyle=':', alpha=0.7, label='Oversold (Crash Phase)')
    
    # Mark critical zones
    ax2.fill_between(df_plot.index, 80, 100, color='red', alpha=0.1)
    ax2.fill_between(df_plot.index, 0, 20, color='blue', alpha=0.1)
    
    today = pd.to_datetime('2026-06-01')
    ax1.axvline(today, color='yellow', linestyle='-', linewidth=2, alpha=0.8, label='Today (2026.06)')
    
    ax2.set_ylabel('M1980_F6 Score (Targeting 4-Week Volatility)', color='cyan', fontsize=14)
    ax2.set_ylim(0, 100)
    
    # Title & Legends
    ax1.set_title('S&P 500 vs VOL_4 Momentum Target (M1980 100x Ensemble | 6-Week Fwd)', color='white', fontsize=18, fontweight='bold')
    
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', fontsize=12)
    
    ax1.grid(True, alpha=0.2)
    ax1.xaxis.set_major_locator(YearLocator())
    ax1.xaxis.set_major_formatter(DateFormatter('%Y'))
    
    plt.tight_layout()
    output_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/SP500_VOL4_F6_Analysis.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Successfully generated: {output_path}")

if __name__ == '__main__':
    plot_sp500_vol4_f6()
