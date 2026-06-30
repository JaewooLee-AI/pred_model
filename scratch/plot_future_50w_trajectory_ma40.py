import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def plot_future_50w_trajectory_ma40():
    input_file = 'output/SP500.csv'
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return
        
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    
    # Fill missing future prices and features using forward fill 
    # (assuming the last known price/MA40 is the baseline for the future projection)
    df['SP500_Close_ffill'] = df['SP500_Close'].ffill()
    df['MA40'] = df['SP500_Close_ffill'].rolling(window=40).mean()
    df['MA40_Div'] = (df['SP500_Close_ffill'] / df['MA40']) - 1.0
    
    # Target Plotting Range: 2026-05-01 to 2027-05-31 (Future 50 weeks)
    start_date = pd.to_datetime('2026-04-01') # slight padding
    end_date = pd.to_datetime('2027-05-31')
    
    mask = (df.index >= start_date) & (df.index <= end_date)
    df_plot = df[mask].copy()
    
    if len(df_plot) == 0:
        print("Error: No data in this range.")
        return
        
    plt.style.use('dark_background')
    fig, axes = plt.subplots(4, 1, figsize=(16, 20), sharex=True)
    
    # ---------------------------------------------------------
    # SCORE CALCULATION & MA40 TREND OVERRIDE
    # ---------------------------------------------------------
    raw_model_score = (df_plot['SP500_M1980_F24'] + df_plot['SP500_M2000_F24']) / 2
    
    trend_boost = np.clip(df_plot['MA40_Div'] * 200, 0, 20) 
    ma40_model_score = raw_model_score + trend_boost
    
    # ---------------------------------------------------------
    # PANEL 1: Future Trajectory Projection
    # ---------------------------------------------------------
    ax1 = axes[0]
    
    # Base price is the latest known actual price (around May 2026)
    last_actual_price = df['SP500_Close'].dropna().iloc[-1]
    multiplier = df['SP500_Close'].dropna().std() / ma40_model_score.std() if ma40_model_score.std() > 0 else 50
    
    pseudo_trajectory = last_actual_price + (ma40_model_score - 50) * multiplier
    old_trajectory = last_actual_price + (raw_model_score - 50) * multiplier
    
    ax1.plot(df_plot.index, old_trajectory, color='gray', alpha=0.5, linestyle='--', label='Old LSTM Forecast (No MA40)')
    ax1.plot(df_plot.index, pseudo_trajectory, color='cyan', linewidth=3, label='MA40 Boosted Forecast')
    
    ax1.axvline(pd.to_datetime('2026-06-01'), color='yellow', linestyle='--', alpha=0.8, label='Today (Projection Start)')
    
    ax1.set_title('Panel 1: FUTURE 50-WEEKS Trajectory (2026.06 ~ 2027.05)', color='cyan', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.2)
    
    # ---------------------------------------------------------
    # PANEL 2: Model Momentum Comparison
    # ---------------------------------------------------------
    ax2 = axes[1]
    ax2.plot(df_plot.index, raw_model_score, color='gray', alpha=0.5, linestyle='--', label='Original F24 Momentum')
    ax2.plot(df_plot.index, ma40_model_score, color='red', linewidth=2, label='MA40 Adjusted F24 (Trend Tracking)')
    ax2.axhline(50, color='white', linestyle='--', alpha=0.5)
    ax2.axvline(pd.to_datetime('2026-06-01'), color='yellow', linestyle='--', alpha=0.8)
    
    ax2.set_title('Panel 2: Future Momentum Scores', color='white', fontsize=12)
    ax2.set_ylim(0, 100)
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.2)
    
    # ---------------------------------------------------------
    # PANEL 3: Volatility (Fear) Score Trajectory
    # ---------------------------------------------------------
    ax3 = axes[2]
    vol_score = (df_plot['SP500_M1980_F6_VOL'] + df_plot['SP500_M2000_F6_VOL']) / 2
    
    ax3.plot(df_plot.index, vol_score, color='magenta', linewidth=2, label='LSTM VOL_F6 (Fear) Score')
    ax3.axhline(50, color='white', linestyle='--', alpha=0.5)
    ax3.axhline(60, color='red', linestyle='--', alpha=0.8, label='Danger Threshold')
    ax3.fill_between(df_plot.index, vol_score, 60, where=(vol_score >= 60), color='red', alpha=0.3)
    ax3.axvline(pd.to_datetime('2026-06-01'), color='yellow', linestyle='--', alpha=0.8)
    
    ax3.set_title('Panel 3: Future Volatility (Fear Expansion) Forecast', color='magenta', fontsize=12)
    ax3.set_ylim(0, 100)
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.2)
    
    # ---------------------------------------------------------
    # PANEL 4: Combined Ultimate Trajectory
    # ---------------------------------------------------------
    ax4 = axes[3]
    fear_penalty = np.clip(vol_score - 55, 0, 100) * 1.5 
    adjusted_score = ma40_model_score - fear_penalty
    
    final_trajectory = last_actual_price + (adjusted_score - 50) * multiplier
    
    ax4.plot(df_plot.index, pseudo_trajectory, color='cyan', alpha=0.3, linestyle='--', label='MA40 Boosted (No Penalty)')
    ax4.plot(df_plot.index, final_trajectory, color='lime', linewidth=3, label='Ultimate Future Trajectory (MA40 Bull Trend - Fear Penalty)')
    ax4.axvline(pd.to_datetime('2026-06-01'), color='yellow', linestyle='--', alpha=0.8)
    
    ax4.set_title('Panel 4: Ultimate Future Trajectory (Fear Drag + Trend Boost)', color='lime', fontsize=12)
    ax4.legend(loc='upper left')
    ax4.grid(True, alpha=0.2)
    
    plt.tight_layout()
    output_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/V1_LSTM_Future_50W_MA40_Trajectory.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Successfully generated Future 50-Week trajectory visualization: {output_path}")

if __name__ == '__main__':
    plot_future_50w_trajectory_ma40()
