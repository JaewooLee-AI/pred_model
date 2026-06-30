import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from matplotlib.dates import DateFormatter, MonthLocator

def predict_kospi_top():
    input_file = 'output/KOSPI.csv'
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return
        
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    
    # Needs to calculate rolling features on the historical data
    df['Weekly_Return'] = df['KOSPI_Close'].pct_change()
    df['ACTUAL_4W_VOL'] = df['Weekly_Return'].rolling(window=4).std() * np.sqrt(52) * 100
    df['MA40'] = df['KOSPI_Close'].rolling(window=40).mean()
    df['MA40_Div'] = (df['KOSPI_Close'] / df['MA40']) - 1.0
    
    # Target Plotting Range: 2025-01-01 to 2027-05-31 (Past to Future)
    start_date = pd.to_datetime('2025-01-01')
    end_date = pd.to_datetime('2027-05-31')
    mask = (df.index >= start_date) & (df.index <= end_date)
    df_plot = df[mask].copy()
    
    if len(df_plot) == 0:
        print("Error: No data in this range.")
        return
        
    # Forward fill Future Data where actual prices/volatility do not exist
    # For future VOL, we fallback to the model's F6 VOL prediction if available, else decay/sustain it
    if 'KOSPI_M1980_F6_VOL' in df_plot.columns:
        model_vol = (df_plot['KOSPI_M1980_F6_VOL'] + df_plot['KOSPI_M2000_F6_VOL']) / 2
        # Blend: use actual VOL historically, model VOL for the future (shifted appropriately if needed, but let's just use F24 direction heavily)
        df_plot['Future_VOL_Proxy'] = df_plot['ACTUAL_4W_VOL'].fillna(model_vol)
    else:
        df_plot['Future_VOL_Proxy'] = df_plot['ACTUAL_4W_VOL'].ffill()

    df_plot['KOSPI_Close_ffill'] = df_plot['KOSPI_Close'].ffill()
    df_plot['MA40_ffill'] = df_plot['MA40'].ffill()
    df_plot['MA40_Div_ffill'] = (df_plot['KOSPI_Close_ffill'] / df_plot['MA40_ffill']) - 1.0
        
    # ---------------------------------------------------------
    # APPLY THE ULTIMATE LOGIC (Crash vs Melt-up)
    # ---------------------------------------------------------
    if 'KOSPI_M1980_F24' in df_plot.columns:
        raw_model_score = (df_plot['KOSPI_M1980_F24'] + df_plot['KOSPI_M2000_F24']) / 2
    else:
        print("F24 scores not found in KOSPI.csv, using F12 or simulated...")
        raw_model_score = (df_plot['KOSPI_M1980_F12'] + df_plot['KOSPI_M2000_F12']) / 2

    filtered_score = raw_model_score.copy()
    vol_proxy = df_plot['Future_VOL_Proxy']
    ma_div = df_plot['MA40_Div_ffill']
    
    # Melt-up Logic (FOMO Rally Boost)
    meltup_mask = (vol_proxy >= 15) & (ma_div > 0.05) & (raw_model_score >= 50)
    
    # Crash Logic (Fear Penalty)
    true_crash_mask = (vol_proxy >= 18) & (ma_div < 0.05) & (raw_model_score < 50)
    
    fear_penalty = np.clip(vol_proxy - 15, 0, 100) * 1.5 
    filtered_score[true_crash_mask] = raw_model_score[true_crash_mask] - fear_penalty[true_crash_mask]
    filtered_score[meltup_mask] = np.clip(raw_model_score[meltup_mask] + 15, 50, 100) # Boost
    
    # Calculate Trajectory
    jan_price = df_plot['KOSPI_Close'].dropna().iloc[0] if len(df_plot['KOSPI_Close'].dropna()) > 0 else 2600
    multiplier = df_plot['KOSPI_Close'].dropna().std() / raw_model_score.std() if raw_model_score.std() > 0 else 30
    final_trajectory = jan_price + (filtered_score - 50) * multiplier
    
    # ---------------------------------------------------------
    # FINDING THE TOP (The point where the Melt-up breaks)
    # ---------------------------------------------------------
    today = pd.to_datetime('2026-06-01')
    future_data = df_plot[df_plot.index > today]
    
    # Top occurs when Filtered Score drops decisively below 50 for the first time in the future,
    # OR when True Crash Mask turns True.
    top_date = None
    for date, score in filtered_score[filtered_score.index > today].items():
        if score < 40: # Decisive break below neutral
            top_date = date
            break
            
    if top_date is None:
        # Fallback if no deep crash is seen, find the peak of the trajectory
        top_date = final_trajectory[final_trajectory.index > today].idxmax()
        
    top_price = final_trajectory.loc[top_date]
    
    # ---------------------------------------------------------
    # PLOTTING
    # ---------------------------------------------------------
    plt.style.use('dark_background')
    fig, axes = plt.subplots(2, 1, figsize=(16, 12), gridspec_kw={'height_ratios': [1, 2]}, sharex=True)
    
    # PANEL 1: Model Score & The Breakdown
    ax1 = axes[0]
    ax1.plot(df_plot.index, raw_model_score, color='gray', alpha=0.4, linestyle='--', label='Raw LSTM Score')
    ax1.plot(df_plot.index, filtered_score, color='lime', linewidth=2, label='Ultimate Logic Score (Melt-up & Crash)')
    ax1.axhline(50, color='white', linestyle='--', alpha=0.5)
    ax1.axvline(today, color='yellow', linestyle=':', alpha=0.8, label='Today (2026.06)')
    
    if top_date:
        ax1.axvline(top_date, color='red', linestyle='-', alpha=0.8)
        ax1.text(top_date, 20, f' Breakdown\n {top_date.strftime("%Y-%m")}', color='red', fontweight='bold')
    
    ax1.set_title('Panel 1: Momentum Breakdown Prediction (When does the rally die?)', color='white', fontsize=14)
    ax1.set_ylim(0, 100)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.2)
    
    # PANEL 2: The Future Trajectory & Top Identification
    ax2 = axes[1]
    ax2.plot(df_plot.index, df_plot['KOSPI_Close'], color='white', alpha=0.5, linewidth=3, label='Actual KOSPI')
    ax2.plot(df_plot.index, final_trajectory, color='lime', linewidth=4, label='Predicted Trajectory')
    
    ax2.axvline(today, color='yellow', linestyle=':', alpha=0.8)
    
    if top_date:
        ax2.axvline(top_date, color='red', linestyle='-', alpha=0.8)
        # Add a big arrow pointing to the top
        ax2.annotate(f'PREDICTED TOP\n{top_date.strftime("%Y-%m")}', 
                     xy=(top_date, top_price), 
                     xytext=(top_date - pd.Timedelta(days=90), top_price * 1.05),
                     arrowprops=dict(facecolor='red', shrink=0.05, width=2, headwidth=10),
                     fontsize=14, color='red', fontweight='bold')
                     
    ax2.set_title(f"Panel 2: KOSPI Future Trajectory (Predicted Peak: {top_date.strftime('%Y년 %m월') if top_date else 'Unknown'})", color='lime', fontsize=16, fontweight='bold')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.2)
    
    ax2.xaxis.set_major_locator(MonthLocator(interval=3))
    ax2.xaxis.set_major_formatter(DateFormatter('%Y-%m'))
    
    plt.tight_layout()
    output_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/KOSPI_Top_Prediction.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Successfully generated KOSPI Top Prediction: {output_path} | Top Date: {top_date.strftime('%Y-%m-%d') if top_date else 'None'}")

if __name__ == '__main__':
    predict_kospi_top()
