import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.dates import DateFormatter, YearLocator

def plot_sp500_ensemble_f6():
    input_file = 'output/SP500.csv'
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return
        
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    
    col_1980 = 'SP500_VOL4_M1980_F6'
    col_2000 = 'SP500_VOL4_M2000_F6'
    
    if col_1980 not in df.columns or col_2000 not in df.columns:
        print(f"Error: Missing score columns in {input_file}.")
        return
        
    # Create Ensemble Score (Average of M1980 and M2000)
    df['Ensemble_F6'] = (df[col_1980] + df[col_2000]) / 2.0
    
    # We want to plot from 2010 to Present/Future
    start_date = pd.to_datetime('2010-01-01')
    mask = (df.index >= start_date)
    df_plot = df[mask].copy()
    
    # Drop rows where Ensemble Score is NaN
    df_plot.dropna(subset=['Ensemble_F6'], inplace=True)
    df_plot['SP500_Close'] = df_plot['SP500_Close'].ffill()
    
    # ---------------------------------------------------------
    # PLOTTING
    # ---------------------------------------------------------
    plt.style.use('dark_background')
    fig, ax1 = plt.subplots(figsize=(18, 10))
    
    # Price
    ax1.plot(df_plot.index, df_plot['SP500_Close'], color='white', alpha=0.5, linewidth=2, label='S&P 500 Price')
    ax1.set_ylabel('S&P 500 Index', color='white', fontsize=14)
    ax1.set_yscale('log')
    
    # Score
    ax2 = ax1.twinx()
    
    # Smooth the ensemble score
    smoothed_score = df_plot['Ensemble_F6'].rolling(window=4, min_periods=1).mean()
    
    ax2.plot(df_plot.index, smoothed_score, color='gold', linewidth=2, label='VOL_4 Ensemble Momentum (F6, Smoothed)')
    ax2.plot(df_plot.index, df_plot['Ensemble_F6'], color='yellow', alpha=0.3, linewidth=1, label='Raw Ensemble F6')
    
    # Reference Lines
    ax2.axhline(50, color='gray', linestyle='--', alpha=0.7)
    ax2.axhline(80, color='red', linestyle=':', alpha=0.7, label='Overbought (Melt-up Phase)')
    ax2.axhline(20, color='blue', linestyle=':', alpha=0.7, label='Oversold (Crash Phase)')
    
    ax2.fill_between(df_plot.index, 80, 100, color='red', alpha=0.1)
    ax2.fill_between(df_plot.index, 0, 20, color='blue', alpha=0.1)
    
    today = pd.to_datetime('2026-06-01')
    ax1.axvline(today, color='lime', linestyle='-', linewidth=2, alpha=0.8, label='Today (2026.06)')
    
    ax2.set_ylabel('Ensemble F6 Score (M1980 + M2000 Average)', color='gold', fontsize=14)
    ax2.set_ylim(0, 100)
    
    # Legends
    ax1.set_title('S&P 500 Ultimate Ensemble VOL_4 Target (M1980+M2000 200x Runs | 6-Week Fwd)', color='white', fontsize=18, fontweight='bold')
    
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left', fontsize=12)
    
    ax1.grid(True, alpha=0.2)
    ax1.xaxis.set_major_locator(YearLocator())
    ax1.xaxis.set_major_formatter(DateFormatter('%Y'))
    
    plt.tight_layout()
    output_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/SP500_Ensemble_VOL4_F6.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Successfully generated: {output_path}")

if __name__ == '__main__':
    plot_sp500_ensemble_f6()
