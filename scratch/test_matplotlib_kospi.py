import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

def main():
    df = pd.read_csv('KOSPI/V16_Strict_OOS/outputs/kospi_v16_final.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    
    start_year, end_year = 2020, 2027
    threshold = 0.40
    
    # Filter data
    mask = (df['Date'].dt.year >= start_year) & (df['Date'].dt.year <= end_year)
    plot_df = df[mask].copy()
    
    if plot_df.empty:
        print("No data.")
        return
        
    # Calculate Custom Signal dynamically based on threshold
    plot_df['Custom_Signal'] = np.where(plot_df['Meta_Probability'] >= threshold, plot_df['Primary_Side'], 0)
    
    # F1 Score
    from sklearn.metrics import f1_score
    hist_mask = plot_df['Meta_Target'].notna()
    if hist_mask.sum() > 0:
        y_true = plot_df.loc[hist_mask, 'Meta_Target'].astype(int)
        y_pred = (plot_df.loc[hist_mask, 'Meta_Probability'] >= threshold).astype(int)
        score = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    else:
        score = 0.0
        
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 11), gridspec_kw={'height_ratios': [3, 1.2]}, sharex=True)
    fig.patch.set_facecolor('white')
    
    # Identify future start
    valid_close = plot_df['KOSPI_Close']
    future_start_date = None
    if valid_close.isna().any():
        future_start_date = plot_df.loc[valid_close.isna(), 'Date'].min()
        
    # Fill in future predictions for continuous line
    plot_df['Plot_Close'] = plot_df['KOSPI_Close'].ffill()
    
    # ------------------ Ax1: Price and signals ------------------
    ax1.plot(plot_df['Date'], plot_df['Plot_Close'], label='True KOSPI Close', color='black', linewidth=2.5)
    ax1.plot(plot_df['Date'], plot_df['V16_Predicted_Close'], label='V16 Predicted Close (Hybrid)', color='#1f77b4', linestyle='--', linewidth=2)
    
    # Background signals
    # We will use axvspan for each block of signals
    dates = plot_df['Date'].values
    signals = plot_df['Custom_Signal'].values
    
    # Draw background regions
    for i in range(len(plot_df) - 1):
        x1, x2 = dates[i], dates[i+1]
        sig = signals[i]
        if sig == 1:
            ax1.axvspan(x1, x2, color='green', alpha=0.12, edgecolor='none')
        elif sig == -1:
            ax1.axvspan(x1, x2, color='red', alpha=0.12, edgecolor='none')
            
    if future_start_date is not None:
        ax1.axvline(future_start_date, color='red', linestyle=':', linewidth=2, label='Future Forecast Start')
        
    ax1.set_title(f'KOSPI V16 Model: Hybrid Trend-Residual Replication | Dynamic F1: {score*100:.2f}% (Thresh: {threshold:.2f})', fontsize=14, fontweight='bold', pad=15)
    ax1.set_ylabel('KOSPI Index Price', fontsize=12)
    ax1.grid(True, alpha=0.3, linestyle=':')
    
    # Custom legend
    handles, labels = ax1.get_legend_handles_labels()
    legend_elements = [
        Line2D([0], [0], color='black', lw=2.5, label='KOSPI Close'),
        Line2D([0], [0], color='#1f77b4', lw=2, linestyle='--', label='V16 Hybrid Prediction'),
        Patch(facecolor='green', alpha=0.15, label='Strategy Long Signal'),
        Patch(facecolor='red', alpha=0.15, label='Strategy Short Signal')
    ]
    if future_start_date is not None:
        legend_elements.append(Line2D([0], [0], color='red', lw=2, linestyle=':', label='Future Forecast Start'))
    ax1.legend(handles=legend_elements, loc='upper left', fontsize=10)
    
    # ------------------ Ax2: Meta Probability ------------------
    ax2.plot(plot_df['Date'], plot_df['Meta_Probability'] * 100, label='Meta Probability', color='purple', linewidth=1.5)
    ax2.axhline(threshold * 100, color='red', linestyle='--', alpha=0.7, label=f'Threshold ({threshold*100:.0f}%)')
    
    # Draw background in ax2 too
    for i in range(len(plot_df) - 1):
        x1, x2 = dates[i], dates[i+1]
        sig = signals[i]
        if sig == 1:
            ax2.axvspan(x1, x2, color='green', alpha=0.12, edgecolor='none')
        elif sig == -1:
            ax2.axvspan(x1, x2, color='red', alpha=0.12, edgecolor='none')
            
    if future_start_date is not None:
        ax2.axvline(future_start_date, color='red', linestyle=':', linewidth=2)
        
    ax2.set_ylabel('Probability (%)', fontsize=12)
    ax2.set_ylim(0, 105)
    ax2.grid(True, alpha=0.3, linestyle=':')
    ax2.legend(loc='lower left', fontsize=10)
    
    plt.tight_layout()
    os.makedirs('scratch/outputs', exist_ok=True)
    plt.savefig('scratch/outputs/kospi_matplotlib_test.png', dpi=150)
    print("Test chart saved successfully to scratch/outputs/kospi_matplotlib_test.png!")

if __name__ == '__main__':
    main()
