import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.dates import DateFormatter, MonthLocator

def plot_kospi_velocity():
    input_file = 'output/KOSPI.csv'
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return
        
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    
    # Target Plotting Range: 2025-01-01 to Future
    start_date = pd.to_datetime('2025-01-01')
    mask = (df.index >= start_date)
    df_plot = df[mask].copy()
    
    if len(df_plot) == 0:
        print("Error: No data in this range.")
        return
        
    # Select Score (Blend F12 and F24 if available, or just F24)
    # Using M1980 and M2000 blended F24 as the main momentum indicator
    if 'KOSPI_M1980_F24' in df_plot.columns and 'KOSPI_M2000_F24' in df_plot.columns:
        df_plot['Score'] = (df_plot['KOSPI_M1980_F24'] + df_plot['KOSPI_M2000_F24']) / 2
    else:
        df_plot['Score'] = df_plot['KOSPI_M1980_F12'] # Fallback
        
    # Calculate Velocity (1st Derivative of Score)
    # We use a 4-week window to smooth out noise
    df_plot['Score_MA4'] = df_plot['Score'].rolling(window=4).mean()
    df_plot['Velocity'] = df_plot['Score_MA4'].diff(4) # Change over 4 weeks
    
    # Calculate Acceleration (2nd Derivative)
    df_plot['Acceleration'] = df_plot['Velocity'].diff(4)
    
    # ---------------------------------------------------------
    # PLOTTING
    # ---------------------------------------------------------
    plt.style.use('dark_background')
    fig, axes = plt.subplots(3, 1, figsize=(16, 15), gridspec_kw={'height_ratios': [2, 1, 1]}, sharex=True)
    
    today = pd.to_datetime('2026-06-01')
    
    # PANEL 1: KOSPI Price & Score
    ax1 = axes[0]
    ax1.plot(df_plot.index, df_plot['KOSPI_Close'], color='white', alpha=0.5, linewidth=3, label='Actual KOSPI')
    
    ax1_tw = ax1.twinx()
    ax1_tw.plot(df_plot.index, df_plot['Score'], color='lime', linewidth=3, label='LSTM Model Score')
    ax1_tw.axhline(50, color='white', linestyle='--', alpha=0.5)
    
    ax1.axvline(today, color='yellow', linestyle=':', alpha=0.8, label='Today (2026.06)')
    ax1.set_title('Panel 1: KOSPI Price vs Momentum Score (2025 ~ Future)', color='white', fontsize=16)
    
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax1_tw.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')
    ax1.grid(True, alpha=0.2)
    ax1_tw.set_ylim(0, 100)
    
    # PANEL 2: Velocity (Speed of Momentum Change)
    ax2 = axes[1]
    colors_vel = ['lime' if v >= 0 else 'red' for v in df_plot['Velocity']]
    ax2.bar(df_plot.index, df_plot['Velocity'], color=colors_vel, width=5, alpha=0.8, label='Velocity (Score Change)')
    ax2.axhline(0, color='white', linestyle='--', alpha=0.5)
    ax2.axvline(today, color='yellow', linestyle=':', alpha=0.8)
    
    # Highlight points where Velocity drops sharply
    for date, vel in df_plot['Velocity'].items():
        if vel < -20: # Sharp drop threshold
            ax2.annotate('Brake!', xy=(date, vel), xytext=(date, vel-10),
                         arrowprops=dict(facecolor='red', shrink=0.05, width=1, headwidth=5),
                         color='red', fontsize=10, ha='center')
                         
    ax2.set_title('Panel 2: Score Velocity (Are we accelerating or hitting the brakes?)', color='white', fontsize=14)
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.2)
    
    # PANEL 3: Acceleration
    ax3 = axes[2]
    colors_acc = ['cyan' if a >= 0 else 'magenta' for a in df_plot['Acceleration']]
    ax3.bar(df_plot.index, df_plot['Acceleration'], color=colors_acc, width=5, alpha=0.6, label='Acceleration')
    ax3.plot(df_plot.index, df_plot['Acceleration'].rolling(4).mean(), color='yellow', label='4W Trend')
    ax3.axhline(0, color='white', linestyle='--', alpha=0.5)
    ax3.axvline(today, color='yellow', linestyle=':', alpha=0.8)
    
    ax3.set_title('Panel 3: Score Acceleration (Momentum of Momentum)', color='white', fontsize=14)
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.2)
    
    ax3.xaxis.set_major_locator(MonthLocator(interval=2))
    ax3.xaxis.set_major_formatter(DateFormatter('%Y-%m'))
    
    plt.tight_layout()
    output_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/KOSPI_Velocity_Analysis.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Successfully generated: {output_path}")

if __name__ == '__main__':
    plot_kospi_velocity()
