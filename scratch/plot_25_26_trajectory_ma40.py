import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def plot_25_26_trajectory_v1_ma40():
    input_file = 'output/SP500.csv'
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return
        
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    
    # Calculate MA40 on the entire historical dataset before filtering dates
    df['MA40'] = df['SP500_Close'].rolling(window=40).mean()
    # Calculate MA40 Divergence (Trend Strength)
    df['MA40_Div'] = (df['SP500_Close'] / df['MA40']) - 1.0
    
    # Target Plotting Range: 2025-01-01 to 2026-05-31 (Extended by user request)
    start_date = pd.to_datetime('2024-12-01')
    end_date = pd.to_datetime('2026-05-31')
    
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
    # Base V1 LSTM Score
    raw_model_score = (df_plot['SP500_M1980_F24'] + df_plot['SP500_M2000_F24']) / 2
    
    # Apply Trend Filter: If the market is solidly above MA40, boost score.
    # Max 20 point boost if trend is strong
    trend_boost = np.clip(df_plot['MA40_Div'] * 200, 0, 20) 
    
    # Override Score: Base Score + Trend Boost
    ma40_model_score = raw_model_score + trend_boost
    
    # ---------------------------------------------------------
    # PANEL 1: Trajectory
    # ---------------------------------------------------------
    ax1 = axes[0]
    ax1.plot(df_plot.index, df_plot['SP500_Close'], color='white', alpha=0.3, linewidth=2, label='Actual Price')
    ax1.plot(df_plot.index, df_plot['MA40'], color='yellow', alpha=0.5, linestyle=':', linewidth=2, label='40-Week MA (Macro Trend)')
    
    jan_price = df_plot['SP500_Close'].dropna().iloc[0] if len(df_plot['SP500_Close'].dropna()) > 0 else 5000
    # multiplier scaling based on historical standard deviation logic
    multiplier = df_plot['SP500_Close'].std() / ma40_model_score.std() if ma40_model_score.std() > 0 else 50
    
    pseudo_trajectory = jan_price + (ma40_model_score - 50) * multiplier
    old_trajectory = jan_price + (raw_model_score - 50) * multiplier
    
    ax1.plot(df_plot.index, old_trajectory, color='gray', alpha=0.5, linestyle='--', label='Old LSTM (No Trend Boost)')
    ax1.plot(df_plot.index, pseudo_trajectory, color='cyan', linewidth=3, label='MA40 Boosted Trajectory')
    
    # Highlight 2026 March War drop
    ax1.axvline(pd.to_datetime('2026-03-01'), color='red', linestyle='-', alpha=0.6)
    ax1.text(pd.to_datetime('2026-03-01'), ax1.get_ylim()[1]*0.95, ' 2026 March\n Iran War Crash', color='red', fontweight='bold')
    
    ax1.set_title('Panel 1: 2025 ~ 2026.05 Trajectory (Actual vs MA40 LSTM Forecast)', color='cyan', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.2)
    
    # ---------------------------------------------------------
    # PANEL 2: Model Momentum Comparison
    # ---------------------------------------------------------
    ax2 = axes[1]
    ax2.plot(df_plot.index, raw_model_score, color='gray', alpha=0.5, linestyle='--', label='Original F24 Momentum')
    ax2.plot(df_plot.index, ma40_model_score, color='red', linewidth=2, label='MA40 Adjusted F24 (Trend Tracking)')
    ax2.axhline(50, color='white', linestyle='--', alpha=0.5)
    
    ax2.axvline(pd.to_datetime('2026-03-01'), color='red', linestyle='-', alpha=0.6)
    
    ax2.set_title('Panel 2: V1 LSTM Momentum (MA40 Trend Correction Applied)', color='white', fontsize=12)
    ax2.set_ylim(20, 100)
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
    ax3.axvline(pd.to_datetime('2026-03-01'), color='red', linestyle='-', alpha=0.6)
    
    ax3.set_title('Panel 3: V1 LSTM Volatility Expansion Forecast', color='magenta', fontsize=12)
    ax3.set_ylim(20, 100)
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.2)
    
    # ---------------------------------------------------------
    # PANEL 4: Combined Ultimate Trajectory
    # ---------------------------------------------------------
    ax4 = axes[3]
    fear_penalty = np.clip(vol_score - 55, 0, 100) * 1.5 
    adjusted_score = ma40_model_score - fear_penalty
    
    final_trajectory = jan_price + (adjusted_score - 50) * multiplier
    
    ax4.plot(df_plot.index, pseudo_trajectory, color='cyan', alpha=0.3, linestyle='--', label='MA40 Boosted (No Penalty)')
    ax4.plot(df_plot.index, final_trajectory, color='lime', linewidth=3, label='Ultimate Trajectory (MA40 Bull Trend - Fear Penalty)')
    
    ax4.axvline(pd.to_datetime('2026-03-01'), color='red', linestyle='-', alpha=0.6)
    
    ax4.set_title('Panel 4: Ultimate V1 Trajectory (MA40 Trend Defense vs VOL Penalty)', color='lime', fontsize=12)
    ax4.legend(loc='upper left')
    ax4.grid(True, alpha=0.2)
    
    plt.tight_layout()
    output_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/V1_LSTM_25_26_MA40_Trajectory.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Successfully generated 2025-2026 trajectory visualization: {output_path}")

if __name__ == '__main__':
    plot_25_26_trajectory_v1_ma40()
