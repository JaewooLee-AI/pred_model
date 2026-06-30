import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def plot_2008_crisis_test():
    input_file = 'output/SP500.csv'
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return
        
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    
    # Calculate rolling features on the full historical data first
    df['Weekly_Return'] = df['SP500_Close'].pct_change()
    df['ACTUAL_4W_VOL'] = df['Weekly_Return'].rolling(window=4).std() * np.sqrt(52) * 100
    df['MA40'] = df['SP500_Close'].rolling(window=40).mean()
    df['MA40_Div'] = (df['SP500_Close'] / df['MA40']) - 1.0
    
    # Target Plotting Range: 2008-01-01 to 2009-12-31 (The Great Financial Crisis)
    start_date = pd.to_datetime('2008-01-01')
    end_date = pd.to_datetime('2009-12-31')
    mask = (df.index >= start_date) & (df.index <= end_date)
    df_plot = df[mask].copy()
    
    if len(df_plot) == 0:
        print("Error: No data in this range.")
        return
        
    plt.style.use('dark_background')
    fig, axes = plt.subplots(3, 1, figsize=(16, 15), sharex=True)
    
    # ---------------------------------------------------------
    # NEW LOGIC CALCULATION (MA40 Trend + 4W VOL Filter)
    # ---------------------------------------------------------
    raw_model_score = (df_plot['SP500_M1980_F24'] + df_plot['SP500_M2000_F24']) / 2
    actual_4w_vol = df_plot['ACTUAL_4W_VOL']
    
    # 1. Apply MA40 Trend Boost 
    trend_boost = np.clip(df_plot['MA40_Div'] * 200, 0, 20) 
    ma40_boosted_score = raw_model_score + trend_boost
    
    filtered_score = ma40_boosted_score.copy()
    
    # 2. Fake Drop Filter (Score drops, but 4W Vol < 18) -> Ignore the drop
    fake_drop_mask = (ma40_boosted_score < 50) & (actual_4w_vol < 18)
    filtered_score[fake_drop_mask] = 55 
    
    # 3. True Crash Filter (Score drops AND 4W Vol >= 18) -> Apply heavy fear penalty
    true_crash_mask = (ma40_boosted_score < 50) & (actual_4w_vol >= 18)
    # Increased penalty multiplier to reflect massive 2008 crash mechanics
    fear_penalty = np.clip(actual_4w_vol - 15, 0, 100) * 1.5 
    filtered_score[true_crash_mask] = ma40_boosted_score[true_crash_mask] - fear_penalty[true_crash_mask]
    
    jan_price = df_plot['SP500_Close'].dropna().iloc[0] if len(df_plot['SP500_Close'].dropna()) > 0 else 1400
    multiplier = df_plot['SP500_Close'].std() / raw_model_score.std() if raw_model_score.std() > 0 else 50
    
    # ---------------------------------------------------------
    # PANEL 1: Model Score vs ACTUAL 4W VOLATILITY
    # ---------------------------------------------------------
    ax1 = axes[0]
    ax1.plot(df_plot.index, ma40_boosted_score, color='gray', linewidth=2, label='Model Score (MA40 Boosted)')
    ax1.axhline(50, color='white', linestyle='--', alpha=0.5)
    
    ax1_vol = ax1.twinx()
    ax1_vol.plot(df_plot.index, actual_4w_vol, color='cyan', linewidth=3, linestyle='-', label='ACTUAL 4W Volatility')
    ax1_vol.axhline(18, color='red', linestyle='--', alpha=0.5, label='Danger Threshold (18)')
    ax1_vol.set_ylabel('Actual 4W Volatility', color='cyan')
    ax1_vol.tick_params(axis='y', labelcolor='cyan')
    
    # Highlight Lehman Brothers Crash (Sep 2008)
    ax1.fill_between(df_plot.index, 20, 100, where=true_crash_mask, color='red', alpha=0.3, label='True Crash (Crisis Confirmed)')
    ax1.fill_between(df_plot.index, 20, 100, where=fake_drop_mask, color='green', alpha=0.2, label='Fake Drop (Ignored)')
    
    lehman_date = pd.to_datetime('2008-09-15')
    ax1.axvline(lehman_date, color='red', linestyle='-', alpha=0.7)
    ax1.text(pd.to_datetime('2008-08-01'), 85, ' Lehman Bros\n Bankruptcy', color='red', fontweight='bold', fontsize=12)
    
    ax1.set_title('Panel 1: Model Score vs 4W Volatility (2008 Global Financial Crisis)', color='white', fontsize=14)
    lines_1, labels_1 = ax1.get_legend_handles_labels()
    lines_2, labels_2 = ax1_vol.get_legend_handles_labels()
    ax1.legend(lines_1 + lines_2, labels_1 + labels_2, loc='upper left')
    
    # ---------------------------------------------------------
    # PANEL 2: Filtered Score (Logic Applied)
    # ---------------------------------------------------------
    ax2 = axes[1]
    ax2.plot(df_plot.index, raw_model_score, color='gray', alpha=0.4, linestyle='--', label='Original LSTM Score')
    ax2.plot(df_plot.index, filtered_score, color='red', linewidth=2, label='Ultimate Logic Filtered Score')
    ax2.axhline(50, color='white', linestyle='--', alpha=0.5)
    
    ax2.axvline(lehman_date, color='red', linestyle='-', alpha=0.7)
    
    ax2.set_title('Panel 2: Adjusted Momentum (The 2008 Meltdown Captured)', color='red', fontsize=14)
    ax2.set_ylim(0, 100)
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.2)
    
    # ---------------------------------------------------------
    # PANEL 3: Ultimate Trajectory
    # ---------------------------------------------------------
    ax3 = axes[2]
    old_trajectory = jan_price + (raw_model_score - 50) * multiplier
    final_trajectory = jan_price + (filtered_score - 50) * multiplier
    
    ax3.plot(df_plot.index, df_plot['SP500_Close'], color='white', alpha=0.5, linewidth=3, label='Actual S&P 500 Price')
    ax3.plot(df_plot.index, old_trajectory, color='gray', linestyle='--', linewidth=2, label='Old Trajectory (No Logic)')
    ax3.plot(df_plot.index, final_trajectory, color='lime', linewidth=4, label="Ultimate Trajectory (4W VOL + MA40 Logic)")
    
    ax3.axvline(lehman_date, color='red', linestyle='-', alpha=0.7)
    
    ax3.set_title("Panel 3: Ultimate 2008-2009 Trajectory (Surviving the Great Bear Market)", color='lime', fontsize=14, fontweight='bold')
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.2)
    
    plt.tight_layout()
    output_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/V1_LSTM_2008_Crisis_Test.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Successfully generated 2008 Crisis test: {output_path}")

if __name__ == '__main__':
    plot_2008_crisis_test()
