import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

def draw_signal_blocks(ax, dates, signals):
    start_idx = None
    current_sig = 0
    for i in range(len(signals)):
        sig = signals[i]
        if sig != current_sig:
            if start_idx is not None and current_sig != 0:
                color = 'green' if current_sig == 1 else 'red'
                ax.axvspan(dates[start_idx], dates[i], facecolor=color, alpha=0.12, edgecolor='none')
            if sig != 0:
                start_idx = i
                current_sig = sig
            else:
                start_idx = None
                current_sig = 0
    if start_idx is not None and current_sig != 0:
        color = 'green' if current_sig == 1 else 'red'
        ax.axvspan(dates[start_idx], dates[-1], facecolor=color, alpha=0.12, edgecolor='none')

def main():
    df = pd.read_csv('KOSPI/V16_Strict_OOS/outputs/kospi_v16_final.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Filter
    plot_df = df[df['Date'].dt.year >= 1995].copy()
    plot_df['Custom_Signal'] = np.where(plot_df['Meta_Probability'] >= 0.40, plot_df['Primary_Side'], 0)
    
    dates = plot_df['Date'].values
    signals = plot_df['Custom_Signal'].values
    
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(plot_df['Date'], plot_df['KOSPI_Close'].ffill(), color='black')
    
    t0 = time.time()
    draw_signal_blocks(ax, dates, signals)
    t1 = time.time()
    
    print(f"Drawing signal blocks took: {(t1-t0)*1000:.2f} ms")
    plt.close(fig)

if __name__ == '__main__':
    main()
