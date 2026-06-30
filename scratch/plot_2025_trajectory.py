import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def plot_2025_trajectory():
    input_file = 'V2/models/SP500.csv'
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return
        
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    
    # Target Plotting Range: 2025-01-01 to 2025-12-31 (50 weeks roughly)
    start_date = pd.to_datetime('2024-12-01')
    end_date = pd.to_datetime('2026-01-31')
    
    mask = (df.index >= start_date) & (df.index <= end_date)
    df_plot = df[mask].copy()
    
    if len(df_plot) == 0:
        print("Error: No data in this range.")
        return
        
    plt.style.use('dark_background')
    fig, axes = plt.subplots(4, 1, figsize=(16, 20), sharex=True)
    
    # --- PANEL 1: Projected Price Trajectory vs Actual (The "Answer") ---
    ax1 = axes[0]
    
    # 1. Actual Price (The Answer - faded out)
    ax1.plot(df_plot.index, df_plot['SP500_Close'], color='white', alpha=0.3, linewidth=2, label='Actual Price (The Answer)')
    
    # 2. Projected Price Trajectory (Model Scores Mapped to Pseudo-Price)
    # We blend M1980 and M2000 Close F24 scores for a robust trajectory
    model_score = (df_plot['SP500_M1980_Close_F24'] + df_plot['SP500_M2000_Close_F24']) / 2
    
    # To overlay the 0-100 score onto the Price scale, we normalize it to start near the price of Jan 2025
    jan_price = df_plot['SP500_Close'].dropna().iloc[0] if len(df_plot['SP500_Close'].dropna()) > 0 else 5000
    
    # A simple pseudo-price mapping: (Score - 50) * multiplier
    multiplier = df_plot['SP500_Close'].std() / model_score.std() if model_score.std() > 0 else 50
    pseudo_trajectory = jan_price + (model_score - 50) * multiplier
    
    ax1.plot(df_plot.index, pseudo_trajectory, color='cyan', linewidth=3, label='Pure Model Trajectory (F24 Price Forecast)')
    
    ax1.set_title('Panel 1: V2 Pure Model Trajectory vs Actual Price (2025 / 50-Weeks)', color='cyan', fontsize=14, fontweight='bold')
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.2)
    
    # --- PANEL 2: Model Momentum (Short/Mid/Long Term Scores) ---
    ax2 = axes[1]
    f6_score = (df_plot['SP500_M1980_Close_F6'] + df_plot['SP500_M2000_Close_F6']) / 2
    f12_score = (df_plot['SP500_M1980_Close_F12'] + df_plot['SP500_M2000_Close_F12']) / 2
    f24_score = (df_plot['SP500_M1980_Close_F24'] + df_plot['SP500_M2000_Close_F24']) / 2
    
    ax2.plot(df_plot.index, f6_score, color='yellow', alpha=0.6, label='F6 (Short Momentum)')
    ax2.plot(df_plot.index, f12_score, color='orange', alpha=0.8, label='F12 (Mid Momentum)')
    ax2.plot(df_plot.index, f24_score, color='red', linewidth=2, label='F24 (Long Momentum)')
    ax2.axhline(50, color='white', linestyle='--', alpha=0.5)
    
    ax2.set_title('Panel 2: V2 Momentum Scores (Directional Probability %)', color='white', fontsize=12)
    ax2.set_ylim(0, 100)
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.2)
    
    # --- PANEL 3: Volatility (Fear) Score Trajectory ---
    ax3 = axes[2]
    # Blend VOL scores
    vol_score = (df_plot['SP500_M1980_VOL_12_Close_F24'] + df_plot['SP500_M2000_VOL_12_Close_F24']) / 2
    
    # Fill danger zones (Scores > 70 mean High Fear Expansion Predicted)
    ax3.plot(df_plot.index, vol_score, color='magenta', linewidth=2, label='Predicted Volatility (Fear) Score')
    ax3.axhline(50, color='white', linestyle='--', alpha=0.5)
    ax3.axhline(70, color='red', linestyle='--', alpha=0.8, label='Danger Threshold')
    
    ax3.fill_between(df_plot.index, vol_score, 70, where=(vol_score >= 70), color='red', alpha=0.3)
    
    ax3.set_title('Panel 3: V2 Volatility Expansion Forecast', color='magenta', fontsize=12)
    ax3.set_ylim(0, 100)
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.2)
    
    # --- PANEL 4: Combined 50-Week Strategy Trajectory (Fear Drag Logic) ---
    ax4 = axes[3]
    # Fear Drag Logic: If VOL > 60, it drags the price momentum down
    fear_penalty = np.clip(vol_score - 60, 0, 100) * 0.5 
    adjusted_score = model_score - fear_penalty
    
    adjusted_trajectory = jan_price + (adjusted_score - 50) * multiplier
    
    ax4.plot(df_plot.index, pseudo_trajectory, color='cyan', alpha=0.3, linestyle='--', label='Original Model Trajectory')
    ax4.plot(df_plot.index, adjusted_trajectory, color='lime', linewidth=3, label='Fear-Adjusted Trajectory (Final)')
    
    ax4.set_title('Panel 4: Ultimate V2 Trajectory (Momentum - Fear Penalty)', color='lime', fontsize=12)
    ax4.legend(loc='upper left')
    ax4.grid(True, alpha=0.2)
    
    plt.tight_layout()
    output_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/V2_2025_Trajectory.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Successfully generated trajectory visualization: {output_path}")

if __name__ == '__main__':
    plot_2025_trajectory()
