import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

def plot_kospi_meltup_test():
    input_file = 'output/KOSPI.csv'
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        # Try finding if KOSPI data exists in raw format
        raw_file = 'datasets/^ks11_d_1980.csv'
        if not os.path.exists(raw_file):
            print("Cannot find KOSPI data.")
            return
        # Dummy fallback just for plotting structure if output/KOSPI doesn't exist
        print("Using raw datasets, not precomputed output...")
        df = pd.read_csv(raw_file, index_col=0, parse_dates=True)
        # Rename for consistency
        df.rename(columns={'Close': 'KOSPI_Close'}, inplace=True)
        df['KOSPI_M1980_F24'] = 70.0 # Dummy
        df['KOSPI_M2000_F24'] = 70.0 # Dummy
    else:
        df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    
    # Needs to calculate rolling features on the full historical data first
    df['Weekly_Return'] = df['KOSPI_Close'].pct_change()
    df['ACTUAL_4W_VOL'] = df['Weekly_Return'].rolling(window=4).std() * np.sqrt(52) * 100
    df['MA40'] = df['KOSPI_Close'].rolling(window=40).mean()
    df['MA40_Div'] = (df['KOSPI_Close'] / df['MA40']) - 1.0
    
    # Target Plotting Range: 2024-01-01 to 2026-06-01 (To capture 2025 H2 Melt-up)
    start_date = pd.to_datetime('2024-01-01')
    end_date = pd.to_datetime('2026-06-01')
    mask = (df.index >= start_date) & (df.index <= end_date)
    df_plot = df[mask].copy()
    
    if len(df_plot) == 0:
        print("Error: No data in this range.")
        return
        
    plt.style.use('dark_background')
    fig, axes = plt.subplots(3, 1, figsize=(16, 15), sharex=True)
    
    # ---------------------------------------------------------
    # NEW LOGIC CALCULATION (Melt-up vs Crash Resolution)
    # ---------------------------------------------------------
    # If the precomputed F24 scores exist, use them, otherwise use a simulated momentum
    if 'KOSPI_M1980_F24' in df_plot.columns:
        raw_model_score = (df_plot['KOSPI_M1980_F24'] + df_plot['KOSPI_M2000_F24']) / 2
    else:
        # Simulate a momentum score based on MA40 divergence for illustration
        raw_model_score = 50 + (df_plot['MA40_Div'] * 200)
        
    actual_4w_vol = df_plot['ACTUAL_4W_VOL']
    
    # 1. Base Score
    filtered_score = raw_model_score.copy()
    
    # 2. Crash vs Melt-up Logics
    # True Crash: VOL is high, AND we are below MA40 (Trend is broken down)
    true_crash_mask = (actual_4w_vol >= 18) & (df_plot['MA40_Div'] < 0)
    
    # Melt-up (FOMO Rally): VOL is high, BUT we are heavily ABOVE MA40 (Trend is rocketing)
    meltup_mask = (actual_4w_vol >= 18) & (df_plot['MA40_Div'] > 0.05)
    
    # Apply logic
    fear_penalty = np.clip(actual_4w_vol - 15, 0, 100) * 1.5 
    
    # Penalty only if it's a True Crash (breaking down)
    filtered_score[true_crash_mask] = raw_model_score[true_crash_mask] - fear_penalty[true_crash_mask]
    
    # BOOST if it's a Melt-up (FOMO)
    filtered_score[meltup_mask] = np.clip(raw_model_score[meltup_mask] + (actual_4w_vol[meltup_mask] - 15) * 1.0, 50, 100)
    
    # ---------------------------------------------------------
    # PANEL 1: KOSPI Price & MA40 (The Context)
    # ---------------------------------------------------------
    ax1 = axes[0]
    ax1.plot(df_plot.index, df_plot['KOSPI_Close'], color='white', linewidth=3, label='KOSPI Actual Price')
    ax1.plot(df_plot.index, df_plot['MA40'], color='yellow', linestyle='--', linewidth=2, label='MA40 Trendline')
    
    ax1.fill_between(df_plot.index, ax1.get_ylim()[0], ax1.get_ylim()[1], where=meltup_mask, color='lime', alpha=0.2, label='Melt-up Zone (FOMO)')
    ax1.fill_between(df_plot.index, ax1.get_ylim()[0], ax1.get_ylim()[1], where=true_crash_mask, color='red', alpha=0.2, label='Crash Zone (Fear)')
    
    ax1.set_title('Panel 1: KOSPI Market Context (Price vs MA40 Trend)', color='white', fontsize=14)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.2)
    
    # ---------------------------------------------------------
    # PANEL 2: 4W VOLATILITY
    # ---------------------------------------------------------
    ax2 = axes[1]
    ax2.plot(df_plot.index, actual_4w_vol, color='cyan', linewidth=3, linestyle='-', label='ACTUAL 4W Volatility')
    ax2.axhline(18, color='red', linestyle='--', alpha=0.5, label='High Volatility Threshold (18)')
    
    # Highlight regions again
    ax2.fill_between(df_plot.index, 0, 100, where=meltup_mask, color='lime', alpha=0.2)
    ax2.fill_between(df_plot.index, 0, 100, where=true_crash_mask, color='red', alpha=0.2)
    
    ax2.set_title('Panel 2: 4W Volatility (Blindly high in both Crash AND Melt-up)', color='cyan', fontsize=14)
    ax2.set_ylim(0, max(actual_4w_vol.max()*1.2, 30))
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.2)
    
    # ---------------------------------------------------------
    # PANEL 3: Adjusted Momentum Score
    # ---------------------------------------------------------
    ax3 = axes[2]
    ax3.plot(df_plot.index, raw_model_score, color='gray', alpha=0.4, linestyle='--', label='Raw Model Score (Confused)')
    ax3.plot(df_plot.index, filtered_score, color='lime', linewidth=3, label='Ultimate Logic Score (Melt-up Boosted)')
    ax3.axhline(50, color='white', linestyle='--', alpha=0.5)
    
    ax3.fill_between(df_plot.index, 20, 100, where=meltup_mask, color='lime', alpha=0.2)
    
    ax3.set_title("Panel 3: Solved Momentum (Greed vs Fear separated by MA40)", color='lime', fontsize=14, fontweight='bold')
    ax3.set_ylim(20, 100)
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.2)
    
    plt.tight_layout()
    output_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/KOSPI_Meltup_Test.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Successfully generated KOSPI Melt-up Test: {output_path}")

if __name__ == '__main__':
    plot_kospi_meltup_test()
