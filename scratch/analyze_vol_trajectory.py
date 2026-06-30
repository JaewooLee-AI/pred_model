import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import os

def generate_vol_trajectory():
    print("--- Generating S&P500 VOL Trajectory Analysis ---")
    
    # 1. Load Data
    master_path = 'output/SP500.csv'
    if not os.path.exists(master_path):
        print(f"Error: {master_path} not found.")
        return
        
    df = pd.read_csv(master_path, index_col='Date', parse_dates=True)
    df = df.sort_index()
    
    # Ensure we have VOL scores and actual VOL
    req_cols = ['SP500_M1980_F6_VOL', 'SP500_M2000_F6_VOL', 'SP500_VOL_12_Close']
    for col in req_cols:
        if col not in df.columns:
            print(f"Error: Missing required column {col}")
            return
            
    # 2. Extract History vs Future
    # History has actual VOL values
    history_df = df.dropna(subset=['SP500_VOL_12_Close']).copy()
    last_historical_date = history_df.index[-1]
    last_vol_value = history_df['SP500_VOL_12_Close'].iloc[-1]
    
    # Future is the 50 weeks after the last historical date
    future_df = df[df.index > last_historical_date].head(50).copy()
    
    if len(future_df) == 0:
        print("Error: No future dates found in master file.")
        return
        
    # 3. Calculate Trajectory based on Scores
    # We create a composite score (0-100). > 50 means VOL will expand. < 50 means VOL will crush.
    # The user noted future scores are 100/88. 
    # Let's average them.
    future_df['Composite_VOL_Score'] = (future_df['SP500_M1980_F6_VOL'] + future_df['SP500_M2000_F6_VOL']) / 2.0
    
    # Trajectory Generation Logic:
    # A score of 50 means no drift. 100 means extreme upward drift (fear expansion).
    # We simulate a path starting from `last_vol_value`
    np.random.seed(42) # For reproducible random walk noise
    
    projected_vol = [last_vol_value]
    
    for i in range(len(future_df)):
        score = future_df['Composite_VOL_Score'].iloc[i]
        
        # Drift: If score is 100, VOL wants to double over 50 weeks.
        # Max drift per week ~ 2-3% increase in volatility space
        drift_factor = (score - 50.0) / 50.0  # Range -1.0 to 1.0
        
        # Base volatility of volatility (how jagged the line is)
        vov = 0.5 
        
        # Step change
        # If score = 94 (avg of 100 and 88), drift factor = 0.88
        # Means massive weekly upward pressure on volatility
        step = (drift_factor * 0.8) + np.random.normal(0, vov)
        
        next_val = max(5.0, projected_vol[-1] + step) # Floor at 5% vol
        projected_vol.append(next_val)
        
    future_df['Projected_VOL'] = projected_vol[1:]
    
    # 4. Plotting
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [2, 1]})
    
    # --- Top Plot: Historical vs Future Trajectory ---
    # Plot last 3 years of history to give context
    plot_start = last_historical_date - pd.DateOffset(years=3)
    hist_plot = history_df[history_df.index >= plot_start]
    
    ax1.plot(hist_plot.index, hist_plot['SP500_VOL_12_Close'], color='white', linewidth=2, label='Historical Volatility (12w)')
    ax1.plot(future_df.index, future_df['Projected_VOL'], color='#FF4500', linewidth=3, linestyle='--', label='Projected Fear Trajectory (Next 50w)')
    
    # Mark the split
    ax1.axvline(x=last_historical_date, color='yellow', linestyle=':', alpha=0.8)
    ax1.text(last_historical_date, ax1.get_ylim()[1]*0.9, ' TODAY ', color='yellow', ha='right', fontweight='bold')
    
    # Aesthetics for Top Plot
    ax1.set_title("S&P500 Volatility (Fear) 50-Week Forward Trajectory", fontsize=18, color='white', pad=20)
    ax1.set_ylabel("Annualized Volatility (%)", fontsize=12, color='white')
    ax1.legend(loc='upper left', frameon=True, facecolor='black', edgecolor='white', labelcolor='white')
    ax1.set_facecolor('#1a1a24')
    fig.patch.set_facecolor('#0d0d14')
    ax1.tick_params(colors='white')
    
    # --- Bottom Plot: Danger Score (Model Output) ---
    ax2.fill_between(future_df.index, future_df['Composite_VOL_Score'], 50, 
                     where=(future_df['Composite_VOL_Score'] >= 50), 
                     color='red', alpha=0.5, interpolate=True, label='Danger Zone (Expanding)')
    
    ax2.fill_between(future_df.index, future_df['Composite_VOL_Score'], 50, 
                     where=(future_df['Composite_VOL_Score'] < 50), 
                     color='green', alpha=0.5, interpolate=True, label='Safe Zone (Crushing)')
                     
    ax2.plot(future_df.index, future_df['Composite_VOL_Score'], color='white', linewidth=2)
    ax2.axhline(y=50, color='yellow', linestyle='-', alpha=0.5)
    
    ax2.set_title("Machine AI Volatility Prediction Score (M1980 + M2000 Ensemble)", fontsize=14, color='white')
    ax2.set_ylabel("Score (0-100)", fontsize=12, color='white')
    ax2.set_ylim(0, 105)
    ax2.set_facecolor('#1a1a24')
    ax2.tick_params(colors='white')
    ax2.legend(loc='lower left', frameon=True, facecolor='black', edgecolor='white', labelcolor='white')
    
    # Format x-axis
    for ax in [ax1, ax2]:
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
    
    plt.tight_layout()
    output_image = 'SP500_VOL_Trajectory.png'
    plt.savefig(output_image, dpi=150, bbox_inches='tight', facecolor=fig.get_facecolor())
    plt.close()
    
    print(f"SUCCESS: Trajectory analysis rendered and saved to {output_image}")

if __name__ == '__main__':
    generate_vol_trajectory()
