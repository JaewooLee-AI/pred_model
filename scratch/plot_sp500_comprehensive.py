import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.dates import DateFormatter, YearLocator, MonthLocator

def plot_sp500_ultimate_analysis():
    input_file = 'output/SP500.csv'
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return
        
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    
    # 1. Ensure required columns exist
    if 'SP500_Close' not in df.columns:
        print("Missing SP500_Close")
        return
        
    # Calculate MA40
    df['MA40'] = df['SP500_Close'].rolling(window=40, min_periods=1).mean()
    
    # Calculate VOL4 Ensemble Score
    col_1980_v = 'SP500_VOL4_M1980_F6'
    col_2000_v = 'SP500_VOL4_M2000_F6'
    
    if col_1980_v in df.columns and col_2000_v in df.columns:
        df['VOL4_F6_Ensemble'] = (df[col_1980_v] + df[col_2000_v]) / 2.0
    elif col_1980_v in df.columns:
        df['VOL4_F6_Ensemble'] = df[col_1980_v]
    else:
        print("Missing VOL4 Scores.")
        return
        
    # Calculate Trend Ensemble (F24) if available as reference
    col_1980_t = 'SP500_M1980_F24'
    col_2000_t = 'SP500_M2000_F24'
    if col_1980_t in df.columns and col_2000_t in df.columns:
        df['Trend_F24_Ensemble'] = (df[col_1980_t] + df[col_2000_t]) / 2.0
    else:
        df['Trend_F24_Ensemble'] = 50 # Dummy baseline if not found
        
    # Calculate Velocity of Volatility
    df['VOL4_Score_MA4'] = df['VOL4_F6_Ensemble'].rolling(4).mean()
    df['VOL_Velocity'] = df['VOL4_Score_MA4'].diff(4)
    
    # Filter Date Range: 2018 to Future (to capture 2019/2020 COVID and current Melt-up)
    start_date = pd.to_datetime('2018-01-01')
    df_plot = df[df.index >= start_date].copy()
    
    # Clean future prices
    df_plot['SP500_Close'] = df_plot['SP500_Close'].ffill()
    df_plot['MA40'] = df_plot['MA40'].ffill()
    
    # Drop rows where VOL4 score is totally absent
    df_plot.dropna(subset=['VOL4_F6_Ensemble'], inplace=True)
    
    # ---------------------------------------------------------
    # PLOTTING
    # ---------------------------------------------------------
    plt.style.use('dark_background')
    fig, axes = plt.subplots(3, 1, figsize=(18, 16), gridspec_kw={'height_ratios': [2, 1.5, 1]}, sharex=True)
    
    today = pd.to_datetime('2026-06-01')
    
    # PANEL 1: S&P 500 Price & MA40
    ax1 = axes[0]
    ax1.plot(df_plot.index, df_plot['SP500_Close'], color='white', alpha=0.8, linewidth=2, label='S&P 500 Price')
    ax1.plot(df_plot.index, df_plot['MA40'], color='magenta', linestyle='--', linewidth=2, label='MA40 (Trend Baseline)')
    
    # Mark Melt-up and Crash based on MA40
    ax1.fill_between(df_plot.index, df_plot['MA40'], df_plot['SP500_Close'], 
                     where=(df_plot['SP500_Close'] >= df_plot['MA40']), facecolor='lime', alpha=0.1, label='Uptrend (Melt-up)')
    ax1.fill_between(df_plot.index, df_plot['MA40'], df_plot['SP500_Close'], 
                     where=(df_plot['SP500_Close'] < df_plot['MA40']), facecolor='red', alpha=0.1, label='Downtrend (Crash)')
                     
    ax1.axvline(today, color='yellow', linestyle=':', alpha=0.8)
    ax1.set_title('Panel 1: S&P 500 Price Dynamics (2018 ~ Future)', color='white', fontsize=16, fontweight='bold')
    ax1.set_yscale('log')
    ax1.legend(loc='upper left', fontsize=12)
    ax1.grid(True, alpha=0.2)
    
    # PANEL 2: Volatility Score (VOL4_F6) vs Trend Score (F24)
    ax2 = axes[1]
    ax2.plot(df_plot.index, df_plot['Trend_F24_Ensemble'], color='gray', alpha=0.5, linewidth=2, label='Trend Momentum (F24)')
    ax2.plot(df_plot.index, df_plot['VOL4_Score_MA4'], color='cyan', linewidth=3, label='Volatility Target Momentum (VOL4 F6, Smoothed)')
    
    ax2.axhline(50, color='white', linestyle='--', alpha=0.5)
    ax2.axhline(80, color='red', linestyle=':', alpha=0.5)
    ax2.axhline(20, color='blue', linestyle=':', alpha=0.5)
    
    # Highlight the 0-convergence zones user mentioned
    ax2.fill_between(df_plot.index, 0, 20, color='blue', alpha=0.2, label='Extreme Oversold / 0 Convergence')
    ax2.fill_between(df_plot.index, 80, 100, color='red', alpha=0.2, label='Extreme Overbought / Volatility Explosion')
    
    ax2.axvline(today, color='yellow', linestyle=':', alpha=0.8)
    ax2.set_title('Panel 2: Volatility Momentum vs Price Trend', color='white', fontsize=14)
    ax2.set_ylim(0, 100)
    ax2.legend(loc='upper left', fontsize=10)
    ax2.grid(True, alpha=0.2)
    
    # PANEL 3: Volatility Acceleration (Velocity of VOL4 Score)
    ax3 = axes[2]
    colors_vel = ['lime' if v >= 0 else 'red' for v in df_plot['VOL_Velocity']]
    ax3.bar(df_plot.index, df_plot['VOL_Velocity'], color=colors_vel, width=5, alpha=0.7, label='Volatility Score Velocity')
    ax3.axhline(0, color='white', linestyle='--', alpha=0.5)
    ax3.axvline(today, color='yellow', linestyle=':', alpha=0.8)
    
    # Annotate critical breaks
    for date, vel in df_plot['VOL_Velocity'].items():
        if date >= pd.to_datetime('2025-01-01') and vel < -25:
            ax3.annotate('Volatility Break!', xy=(date, vel), xytext=(date, vel-15),
                         arrowprops=dict(facecolor='red', shrink=0.05, width=1, headwidth=5),
                         color='red', fontsize=9, ha='center')
                         
    ax3.set_title('Panel 3: Velocity of Volatility (Speed of Energy Accumulation/Release)', color='white', fontsize=14)
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.2)
    
    ax3.xaxis.set_major_locator(YearLocator())
    ax3.xaxis.set_major_formatter(DateFormatter('%Y'))
    
    plt.tight_layout()
    output_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/SP500_Ultimate_Analysis.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Successfully generated: {output_path}")

if __name__ == '__main__':
    plot_sp500_ultimate_analysis()
