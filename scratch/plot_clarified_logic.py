import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def plot_clarified_logic():
    input_file = 'output/SP500.csv'
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return
        
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    
    # Target Plotting Range: 2025-01-01 to Today (2026-06-01). We ignore the future projection completely.
    start_date = pd.to_datetime('2024-12-01')
    end_date = pd.to_datetime('2026-06-01')
    mask = (df.index >= start_date) & (df.index <= end_date)
    df_plot = df[mask].copy()
    
    if len(df_plot) == 0:
        print("Error: No data in this range.")
        return
        
    plt.style.use('dark_background')
    fig, axes = plt.subplots(3, 1, figsize=(16, 15), sharex=True)
    
    # ---------------------------------------------------------
    # CLARIFIED LOGIC (Using ACTUAL VOLATILITY, not predicted score)
    # ---------------------------------------------------------
    raw_model_score = (df_plot['SP500_M1980_F24'] + df_plot['SP500_M2000_F24']) / 2
    actual_vol = df_plot['SP500_VOL_12_Close'] # This is the REAL historical volatility
    
    filtered_score = raw_model_score.copy()
    
    # Condition: 
    # If Model Score < 50 (Predicts Drop) 
    # AND ACTUAL VOL < 18 (Market is calm, no real panic)
    # Then -> FAKE DROP. Ignore.
    fake_drop_mask = (raw_model_score < 50) & (actual_vol < 18)
    filtered_score[fake_drop_mask] = 55  # Defend the score
    
    # If TRUE CRASH (Score < 50 AND ACTUAL VOL >= 18), penalize heavily
    true_crash_mask = (raw_model_score < 50) & (actual_vol >= 18)
    fear_penalty = np.clip(actual_vol - 15, 0, 100) * 2.0 
    filtered_score[true_crash_mask] = raw_model_score[true_crash_mask] - fear_penalty[true_crash_mask]
    
    jan_price = df_plot['SP500_Close'].dropna().iloc[0] if len(df_plot['SP500_Close'].dropna()) > 0 else 5000
    multiplier = df_plot['SP500_Close'].std() / raw_model_score.std() if raw_model_score.std() > 0 else 50
    
    # ---------------------------------------------------------
    # PANEL 1: Model Score vs ACTUAL VOLATILITY
    # ---------------------------------------------------------
    ax1 = axes[0]
    ax1.plot(df_plot.index, raw_model_score, color='gray', linewidth=2, label='Model Direction Score (F24)')
    ax1.axhline(50, color='white', linestyle='--', alpha=0.5)
    
    # Plot ACTUAL VOL on a secondary Y-axis to avoid confusion
    ax1_vol = ax1.twinx()
    ax1_vol.plot(df_plot.index, actual_vol, color='cyan', linewidth=2, linestyle='-', label='ACTUAL Volatility (Real Market)')
    ax1_vol.axhline(18, color='red', linestyle='--', alpha=0.5, label='Actual Vol Danger Threshold')
    ax1_vol.set_ylabel('Actual Volatility', color='cyan')
    ax1_vol.tick_params(axis='y', labelcolor='cyan')
    
    # Highlight Fake vs True
    ax1.fill_between(df_plot.index, 20, 100, where=fake_drop_mask, color='green', alpha=0.2, label='Fake Drop (Ignored)')
    ax1.fill_between(df_plot.index, 20, 100, where=true_crash_mask, color='red', alpha=0.2, label='True Crash (Confirmed)')
    
    ax1.set_title('Panel 1: Model Score vs ACTUAL Volatility (Solving the Confusion)', color='white', fontsize=14)
    # combine legends
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax1_vol.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')
    
    # ---------------------------------------------------------
    # PANEL 2: Filtered Score (Logic Applied)
    # ---------------------------------------------------------
    ax2 = axes[1]
    ax2.plot(df_plot.index, raw_model_score, color='gray', alpha=0.4, linestyle='--', label='Raw Score (F24)')
    ax2.plot(df_plot.index, filtered_score, color='red', linewidth=2, label='Logic Filtered Score (Actual VOL Applied)')
    ax2.axhline(50, color='white', linestyle='--', alpha=0.5)
    
    ax2.set_title('Panel 2: Adjusted Momentum (Fake Drops Erased via Actual VOL)', color='red', fontsize=14)
    ax2.set_ylim(20, 100)
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.2)
    
    # ---------------------------------------------------------
    # PANEL 3: Ultimate Trajectory
    # ---------------------------------------------------------
    ax3 = axes[2]
    old_trajectory = jan_price + (raw_model_score - 50) * multiplier
    final_trajectory = jan_price + (filtered_score - 50) * multiplier
    
    ax3.plot(df_plot.index, df_plot['SP500_Close'], color='white', alpha=0.5, linewidth=3, label='Actual Price (The Answer)')
    ax3.plot(df_plot.index, old_trajectory, color='gray', linestyle='--', linewidth=2, label='Old Trajectory (No Logic)')
    ax3.plot(df_plot.index, final_trajectory, color='lime', linewidth=4, label="Ultimate Trajectory (Actual VOL Filter Applied)")
    
    ax3.set_title("Panel 3: Ultimate Trajectory (Using ACTUAL Volatility Logic)", color='lime', fontsize=14, fontweight='bold')
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.2)
    
    plt.tight_layout()
    output_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/V1_LSTM_Clarified_Logic.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Successfully generated Clarified Logic visualization: {output_path}")

if __name__ == '__main__':
    plot_clarified_logic()
