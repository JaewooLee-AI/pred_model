import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.dates import DateFormatter, MonthLocator

def plot_kospi_2025():
    # Load KOSPI base data to get actual prices
    base_file = 'datasets/^kospi_d.csv'
    scores_file = 'scratch/kospi_2025_scores.csv'
    
    if not os.path.exists(base_file) or not os.path.exists(scores_file):
        print("Missing required files.")
        return
        
    df_base = pd.read_csv(base_file, index_col='Date', parse_dates=True)
    df_scores = pd.read_csv(scores_file, index_col=0, parse_dates=True)
    
    # Merge on date
    df_merged = df_base[['Close']].join(df_scores, how='inner')
    
    # We want to plot from 2025-01-01 to Present
    df_plot = df_merged[df_merged.index >= '2025-01-01'].copy()
    
    if len(df_plot) == 0:
        print("No data available to plot.")
        return
        
    plt.style.use('dark_background')
    fig, axes = plt.subplots(2, 1, figsize=(16, 12), gridspec_kw={'height_ratios': [2, 1]}, sharex=True)
    
    # Panel 1: KOSPI Actual Price Trajectory
    ax1 = axes[0]
    ax1.plot(df_plot.index, df_plot['Close'], color='white', linewidth=3, label='KOSPI Actual Close')
    
    # Predict short-term future projection (6 weeks ahead) based on the latest score
    latest_score = df_plot['V1_F6_Score'].iloc[-1]
    latest_price = df_plot['Close'].iloc[-1]
    latest_date = df_plot.index[-1]
    future_date = latest_date + pd.Timedelta(weeks=6)
    
    # Simple multiplier for visualization: scale (score - 50) to index points
    price_delta = (latest_score - 50) * 15 # 1 point of score = 15 KOSPI points
    future_price = latest_price + price_delta
    
    ax1.plot([latest_date, future_date], [latest_price, future_price], color='lime' if latest_score >= 50 else 'red', 
             linestyle='--', linewidth=3, marker='o', markersize=10,
             label=f'Predicted 6-Week Fwd ({future_date.strftime("%Y-%m-%d")})')
             
    # Annotation
    ax1.annotate(f"{future_price:.0f} pt\nScore: {latest_score:.1f}", 
                 xy=(future_date, future_price), 
                 xytext=(10, 10), textcoords="offset points",
                 color='lime' if latest_score >= 50 else 'red', fontweight='bold', fontsize=12)
    
    ax1.set_title('KOSPI 2025-Present Trajectory & V1 Fast Engine Forecast (F6)', color='white', fontsize=16, fontweight='bold')
    ax1.grid(True, alpha=0.2)
    ax1.legend(loc='upper left', fontsize=12)
    
    # Panel 2: Momentum Score
    ax2 = axes[1]
    
    colors = ['lime' if s >= 50 else 'red' for s in df_plot['V1_F6_Score']]
    ax2.bar(df_plot.index, df_plot['V1_F6_Score'], color=colors, width=5, alpha=0.7)
    ax2.axhline(50, color='white', linestyle='--', alpha=0.5)
    
    # Add a smooth trendline
    ax2.plot(df_plot.index, df_plot['V1_F6_Score'].rolling(4).mean(), color='yellow', linewidth=2, label='4W Moving Avg')
    
    ax2.set_title('10-Core V1 Engine Momentum Score (F6)', color='white', fontsize=14)
    ax2.set_ylim(0, 100)
    ax2.grid(True, alpha=0.2)
    ax2.legend(loc='upper left')
    
    ax2.xaxis.set_major_locator(MonthLocator(interval=2))
    ax2.xaxis.set_major_formatter(DateFormatter('%Y-%m'))
    
    plt.tight_layout()
    out_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/KOSPI_2025_Forecast.png'
    plt.savefig(out_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Plot saved successfully to {out_path}")

if __name__ == '__main__':
    plot_kospi_2025()
