import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def plot_new_logic_trajectory():
    input_file = 'output/SP500.csv'
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return
        
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    
    # Target Plotting Range: 2025-01-01 to 2027-05-31 (Past to Future)
    start_date = pd.to_datetime('2024-12-01')
    end_date = pd.to_datetime('2027-05-31')
    mask = (df.index >= start_date) & (df.index <= end_date)
    df_plot = df[mask].copy()
    
    # Fill future prices
    df_plot['SP500_Close_ffill'] = df_plot['SP500_Close'].ffill()
    
    # ---------------------------------------------------------
    # NEW LOGIC CALCULATION (User's Idea: True Crash Filter)
    # ---------------------------------------------------------
    raw_model_score = (df_plot['SP500_M1980_F24'] + df_plot['SP500_M2000_F24']) / 2
    vol_score = (df_plot['SP500_M1980_F6_VOL'] + df_plot['SP500_M2000_F6_VOL']) / 2
    
    filtered_score = raw_model_score.copy()
    
    # Condition: 
    # If Model Score < 50 (Predicts Drop) 
    # AND VOL Score < 55 (No fear, low volatility)
    # Then -> It's a FAKE DROP (Grind up or mild consolidation). Ignore the drop!
    fake_drop_mask = (raw_model_score < 50) & (vol_score < 55)
    
    # Defend the score back to neutral/mild bull (e.g., 55) so the trajectory doesn't crash
    filtered_score[fake_drop_mask] = 55 
    
    # If it's a TRUE CRASH (Score < 50 AND VOL > 55), we apply fear drag
    true_crash_mask = (raw_model_score < 50) & (vol_score >= 55)
    fear_penalty = np.clip(vol_score - 55, 0, 100) * 1.5 
    filtered_score[true_crash_mask] = raw_model_score[true_crash_mask] - fear_penalty[true_crash_mask]
    
    plt.style.use('dark_background')
    fig, axes = plt.subplots(4, 1, figsize=(16, 20), sharex=True)
    
    jan_price = df_plot['SP500_Close'].dropna().iloc[0] if len(df_plot['SP500_Close'].dropna()) > 0 else 5000
    multiplier = df_plot['SP500_Close'].dropna().std() / raw_model_score.std() if raw_model_score.std() > 0 else 50
    
    # ---------------------------------------------------------
    # PANEL 1: Model Score vs VOL Score (The Signal)
    # ---------------------------------------------------------
    ax1 = axes[0]
    ax1.plot(df_plot.index, raw_model_score, color='gray', linewidth=2, label='Direction Score (F24)')
    ax1.plot(df_plot.index, vol_score, color='magenta', linewidth=2, linestyle='--', label='Volatility Score (Fear Sensor)')
    ax1.axhline(50, color='white', linestyle='--', alpha=0.5)
    ax1.axhline(55, color='red', linestyle='--', alpha=0.3, label='Fear Threshold (55)')
    
    # Highlight Fake Drops
    ax1.fill_between(df_plot.index, 20, 100, where=fake_drop_mask, color='green', alpha=0.2, label='Fake Drop (Ignored)')
    # Highlight True Crashes
    ax1.fill_between(df_plot.index, 20, 100, where=true_crash_mask, color='red', alpha=0.2, label='True Crash (Confirmed)')
    
    ax1.axvline(pd.to_datetime('2026-06-01'), color='yellow', linestyle=':', alpha=0.8)
    ax1.set_title('Panel 1: Direction vs Volatility (Identifying Fake vs True Drops)', color='white', fontsize=12)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.2)
    
    # ---------------------------------------------------------
    # PANEL 2: Filtered Score (The Logic Applied)
    # ---------------------------------------------------------
    ax2 = axes[1]
    ax2.plot(df_plot.index, raw_model_score, color='gray', alpha=0.4, linestyle='--', label='Raw Score (F24)')
    ax2.plot(df_plot.index, filtered_score, color='red', linewidth=2, label='Logic Filtered Score')
    ax2.axhline(50, color='white', linestyle='--', alpha=0.5)
    ax2.axvline(pd.to_datetime('2026-06-01'), color='yellow', linestyle=':', alpha=0.8)
    
    ax2.set_title('Panel 2: Adjusted Momentum (Fake Drops Erased, True Crashes Amplified)', color='red', fontsize=12)
    ax2.set_ylim(20, 100)
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.2)
    
    # ---------------------------------------------------------
    # PANEL 3: Original Trajectory (Without Logic)
    # ---------------------------------------------------------
    ax3 = axes[2]
    old_trajectory = jan_price + (raw_model_score - 50) * multiplier
    ax3.plot(df_plot.index, df_plot['SP500_Close'], color='white', alpha=0.3, linewidth=2, label='Actual Price')
    ax3.plot(df_plot.index, old_trajectory, color='gray', linestyle='--', linewidth=2, label='Original Trajectory (Fell for fake drops)')
    ax3.axvline(pd.to_datetime('2026-06-01'), color='yellow', linestyle=':', alpha=0.8)
    
    ax3.set_title('Panel 3: Old Trajectory (Vulnerable to Fake Drops)', color='gray', fontsize=12)
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.2)
    
    # ---------------------------------------------------------
    # PANEL 4: Ultimate Trajectory (With User's Logic)
    # ---------------------------------------------------------
    ax4 = axes[3]
    final_trajectory = jan_price + (filtered_score - 50) * multiplier
    
    ax4.plot(df_plot.index, df_plot['SP500_Close'], color='white', alpha=0.3, linewidth=2, label='Actual Price')
    ax4.plot(df_plot.index, final_trajectory, color='lime', linewidth=3, label="Ultimate Trajectory (User's Vol-Filter Logic)")
    ax4.axvline(pd.to_datetime('2026-06-01'), color='yellow', linestyle=':', alpha=0.8, label='Today')
    
    ax4.set_title("Panel 4: Ultimate Trajectory (User's Volatility-Confirmation Logic)", color='lime', fontsize=12, fontweight='bold')
    ax4.legend(loc='upper left')
    ax4.grid(True, alpha=0.2)
    
    plt.tight_layout()
    output_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/V1_LSTM_User_Logic_Trajectory.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Successfully generated User Logic trajectory visualization: {output_path}")

if __name__ == '__main__':
    plot_new_logic_trajectory()
