#!/usr/bin/env python
# coding: utf-8
"""USDKRW Macro Momentum Master Analysis

Tests multiple architectural combinations (S&P 500 style, KOSPI style, 10YUSB style)
on USDKRW to find the optimal ROC-AUC model for predicting the 50-week future trend.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import warnings

warnings.filterwarnings('ignore')

def main():
    print("==================================================================")
    print("       USDKRW SYSTEMATIC ALL-FEATURE MASTER ANALYSIS (v1.0)       ")
    print("==================================================================")
    
    # 1. Load Data
    df = pd.read_csv('output/USDKRW.csv', index_col='Date', parse_dates=True)
    df = df.sort_index()
    
    # Forward-fill USDKRW_Close if missing
    if 'USDKRW_Close' in df.columns:
        df['USDKRW_Close'] = df['USDKRW_Close'].ffill()
    else:
        # Fallback if USDKRW_Close wasn't mapped perfectly, load from raw
        raw = pd.read_csv('datasets/usdkrw_d_1980.csv', index_col='Date', parse_dates=True)
        raw_weekly = raw[['Close']].resample('W-FRI').last().rename(columns={'Close':'USDKRW_Close'})
        df = df.join(raw_weekly, how='left')
        df['USDKRW_Close'] = df['USDKRW_Close'].ffill()
        
    # Define Binary Target (Future 50 weeks return > 0)
    df['Future_50w'] = (df['USDKRW_Close'].shift(-50) > df['USDKRW_Close']).astype(int)
    
    # 2. Build Various Ensemble Architectures
    
    # Type A: S&P 500 Style (Trend Following - Heavy Long-term Anchor)
    # Using F24 from M1980 and M2000
    df['TypeA_SP500'] = df[['USDKRW_M1980_F24', 'USDKRW_M2000_F24']].mean(axis=1)
    
    # Type B: 10YUSB Style (Bond Yield - Modern Mid-term Anchor)
    # Using M2000_F12 as main anchor and F6 as trigger
    df['TypeB_10YUSB'] = df['USDKRW_M2000_F12'] * 0.7 + df['USDKRW_M2000_F6'] * 0.3
    
    # Type C: KOSPI Style (Mean Reversion - Inverse Short-term Momentum)
    # Using F12 as anchor + (100 - F6) as contrarian trigger
    df['TypeC_KOSPI_1980'] = df['USDKRW_M1980_F12'] * 0.7 + (100 - df['USDKRW_M1980_F6']) * 0.3
    df['TypeC_KOSPI_2000'] = df['USDKRW_M2000_F12'] * 0.7 + (100 - df['USDKRW_M2000_F6']) * 0.3
    
    # Advanced Hybrids
    # Since Inverted M1980_F6 is so strong universally, and M2000_F12 is strong recently.
    df['Hybrid_A'] = df['USDKRW_M2000_F12'] * 0.5 + (100 - df['USDKRW_M1980_F6']) * 0.5
    df['Hybrid_B'] = df['USDKRW_M2000_F12'] * 0.3 + (100 - df['USDKRW_M1980_F6']) * 0.7
    df['Hybrid_C'] = df['USDKRW_M2000_F12'] * 0.7 + (100 - df['USDKRW_M1980_F6']) * 0.3
    
    # Simple Baselines
    df['Base_M1980_F6'] = df['USDKRW_M1980_F6']
    df['Base_M1980_F12'] = df['USDKRW_M1980_F12']
    df['Base_M1980_F24'] = df['USDKRW_M1980_F24']
    df['Base_M2000_F6'] = df['USDKRW_M2000_F6']
    df['Base_M2000_F12'] = df['USDKRW_M2000_F12']
    df['Base_M2000_F24'] = df['USDKRW_M2000_F24']
    
    # 3. Analyze Historical Predictability (ROC-AUC)
    print("\n[PART 1] ROC-AUC Validation (Predicting Future_50w)")
    print("-" * 75)
    
    eval_df = df[df['USDKRW_Close'].notna() & df['Future_50w'].notna()].copy()
    
    periods = [
        ("Full 30-Year Era (1995-2025)", eval_df.index.min(), eval_df.index.max()),
        ("Pre-M2000 Era (1995-2007)", "1995-12-23", "2007-12-20"),
        ("Post-M2000 Era (2007-2025)", "2007-12-21", eval_df.index.max()),
        ("Recent Crisis Era (2020-2025)", "2020-01-01", eval_df.index.max())
    ]
    
    feature_list = [
        'Base_M1980_F6', 'Base_M1980_F12', 'Base_M1980_F24',
        'Base_M2000_F6', 'Base_M2000_F12', 'Base_M2000_F24',
        'TypeA_SP500', 'TypeB_10YUSB', 'TypeC_KOSPI_1980', 'TypeC_KOSPI_2000',
        'Hybrid_A', 'Hybrid_B', 'Hybrid_C'
    ]
    
    for name, start, end in periods:
        sub = eval_df.loc[start:end]
        n_rows = len(sub)
        if n_rows == 0:
            continue
        print(f"Period: {name} (N={n_rows})")
        
        results = []
        for feat in feature_list:
            valid_sub = sub[[feat, 'Future_50w']].dropna()
            n_valid = len(valid_sub)
            if n_valid < 10:
                continue
            
            y_true = valid_sub['Future_50w']
            y_score = valid_sub[feat] / 100.0
            auc = roc_auc_score(y_true, y_score)
            
            # Check inverted AUC for contrarian potential
            auc_inv = roc_auc_score(y_true, 1 - y_score)
            is_inverted = False
            if auc_inv > auc:
                auc = auc_inv
                is_inverted = True
                
            results.append((feat, auc, is_inverted, n_valid))
            
        # Sort by best AUC
        results.sort(key=lambda x: x[1], reverse=True)
        
        for feat, auc, inv, n in results[:5]: # Show top 5
            note = " (Inverted*)" if inv else ""
            print(f"    - {feat:<20} : ROC-AUC = {auc:.4f}{note}")
        print("-" * 75)

    # 4. Generate Unified USDKRW v2.0
    # Base "Calm" Model
    calm_score = df['USDKRW_M2000_F12'] * 0.5 + (100 - df['USDKRW_M1980_F6']) * 0.5
    
    # --- NEW: Volatility-Adjusted Dynamic Hybrid (VOL_12) ---
    if 'USDKRW_VOL_12' in df.columns:
        vol_median = df['USDKRW_VOL_12'].median()
        df['VOL_12_clean'] = df['USDKRW_VOL_12'].fillna(vol_median)
        
        # Panic Model: During high vol (Risk-Off panic), short-term momentum (F6) often spikes violently.
        # We increase the weight of the short-term direct momentum (F6) and F12 anchor.
        panic_score = df['USDKRW_M2000_F12'] * 0.4 + df['USDKRW_M1980_F6'] * 0.6
        
        # Apply threshold (Threshold = 12% annualized volatility for currency)
        df['Dynamic_VOL_Adjusted'] = np.where(df['VOL_12_clean'] < 12.0, calm_score, panic_score)
        df['USDKRW_v2'] = df['Dynamic_VOL_Adjusted']
        
        # Add to feature list for future AUC reporting if needed
        if 'Dynamic_VOL_Adjusted' not in feature_list:
            feature_list.append('Dynamic_VOL_Adjusted')
    else:
        df['USDKRW_v2'] = calm_score
        
    df['USDKRW_v2_Spread'] = (100 - df['USDKRW_M1980_F6']) - df['USDKRW_M2000_F12']
    
    # Generate Future Forecast (June 2026 - May 2027) & Virtual Trajectory
    print("\n[PART 2] Generating Future Forecast & Virtual Price Trajectory...")
    future_df = df.loc['2026-05-29':'2027-05-07'].copy()
    
    # --- Virtual Price Trajectory Engine ---
    last_known_price = df['USDKRW_Close'].dropna().iloc[-1] if 'USDKRW_Close' in df.columns else 1300.0
    
    future_df['Expected_Weekly_Ret'] = (future_df['USDKRW_v2'] - 50) * 0.0003
    future_df['Cumulative_Multiplier'] = (1 + future_df['Expected_Weekly_Ret']).cumprod()
    future_df['Virtual_USDKRW_Price'] = last_known_price * future_df['Cumulative_Multiplier']
    
    future_cols = [
        'USDKRW_M1980_F6', 'USDKRW_M1980_F12', 'USDKRW_M1980_F24',
        'USDKRW_M2000_F6', 'USDKRW_M2000_F12', 'USDKRW_M2000_F24',
        'USDKRW_v2', 'USDKRW_v2_Spread', 'Virtual_USDKRW_Price'
    ]
    if 'USDKRW_VOL_12' in future_df.columns:
        future_cols.append('USDKRW_VOL_12')
        
    future_forecast = future_df[future_cols].copy()
    future_forecast.to_csv('output/USDKRW_Ensemble_Forecast.csv')
    print(f"Saved {len(future_forecast)} forecast weeks to output/USDKRW_Ensemble_Forecast.csv")
    
    # 6. Premium Plot Generation (Dark Theme, High Resolution)
    plt.style.use('dark_background')
    fig, (ax0, ax1, ax2, ax3) = plt.subplots(4, 1, figsize=(15, 20), sharex=True, dpi=300,
                                          gridspec_kw={'height_ratios': [1.5, 1.5, 1, 1]})
    
    c_v2 = '#00f2fe'       # Vibrant Neon Cyan
    c_price = '#f39c12'    # Solid Orange for Price
    c_anchor = '#2ecc71'   # Emerald Green
    c_oscillator = '#ff4b4b' # Coral Red
    
    # Plot 0: Virtual Price Trajectory
    ax0.plot(future_df.index, future_df['Virtual_USDKRW_Price'], color=c_price, linewidth=4, label='USDKRW Virtual Exchange Rate Trajectory (Estimated)')
    ax0.set_title('USDKRW Projected Exchange Rate Trajectory Engine\n(Derived by accumulating weekly momentum probability vs baseline)', fontsize=16, fontweight='bold', pad=15)
    ax0.set_ylabel('Virtual Exchange Rate (KRW/USD)', fontsize=12)
    ax0.legend(loc='upper left', framealpha=0.3, fontsize=10)
    ax0.grid(True, color='#333333', linestyle='--', alpha=0.5)
    
    # Plot 1: Main v2.0
    ax1.plot(future_df.index, future_df['USDKRW_v2'], color=c_v2, linewidth=3.5, label='USDKRW Dynamic VOL-Adjusted Ensemble (v2.0)', alpha=1.0)
    
    # Highlight macro inflections based on trend (Example ranges for illustration)
    ax1.axhline(60, color='#ff4b4b', linestyle=':', label='Overbought Ceiling (60+)', alpha=0.6)
    ax1.axhline(40, color='#2ecc71', linestyle=':', label='Oversold Floor (40-)', alpha=0.6)
    ax1.axhline(50, color='gray', linestyle='--', alpha=0.4)
    
    ax1.set_title('Macro Trend Momentum Score (Probability of Upside)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Momentum Score (%)', fontsize=12)
    ax1.legend(loc='upper right', framealpha=0.3, fontsize=10)
    ax1.grid(True, color='#333333', linestyle='--', alpha=0.5)
    ax1.set_ylim(-5, 105)
    
    # Plot 2: Spread (Acceleration)
    colors = ['#ff4b4b' if x > 0 else '#2ecc71' for x in future_df['USDKRW_v2_Spread']]
    ax2.bar(future_df.index, future_df['USDKRW_v2_Spread'], color=colors, alpha=0.7, width=5, label='USDKRW Acceleration Spread')
    ax2.axhline(0, color='white', linewidth=1, alpha=0.5)
    ax2.set_ylabel('Acceleration (Spread)', fontsize=12)
    ax2.set_title('Momentum Acceleration (Risk-Off vs Risk-On Pressure)', fontsize=13, fontweight='bold')
    ax2.legend(loc='upper right', framealpha=0.3, fontsize=9)
    ax2.grid(True, color='#333333', linestyle='--', alpha=0.5)
    
    # Plot 3: Volatility Environment
    if 'USDKRW_VOL_12' in future_df.columns:
        ax3.plot(future_df.index, future_df['USDKRW_VOL_12'], color='#9b59b6', linewidth=2.5, label='USDKRW_VOL_12 (12-Week Volatility %)')
        ax3.axhline(12, color='white', linestyle='--', alpha=0.5, label='Panic Threshold (12%)')
        ax3.set_ylabel('Volatility (%)', fontsize=12)
        ax3.set_title('Market Volatility Environment (Determines Dynamic Weights)', fontsize=13, fontweight='bold')
        ax3.legend(loc='upper left', framealpha=0.3, fontsize=9)
        ax3.grid(True, color='#333333', linestyle='--', alpha=0.5)
    else:
        # Fallback Components
        ax3.plot(future_df.index, future_df['USDKRW_M2000_F12'], color=c_anchor, label='M2000_F12 (Macro Base Trend Anchor)', alpha=0.8, linewidth=2.0)
        ax3.plot(future_df.index, 100 - future_df['USDKRW_M1980_F6'], color=c_oscillator, label='100 - M1980_F6 (Inverted Short-Term Shock Trigger)', alpha=0.8, linewidth=2.0)
        ax3.axhline(50, color='white', linestyle='--', alpha=0.3)
        ax3.set_ylabel('Component Score (%)', fontsize=12)
        ax3.set_title('Hybrid Component Analysis', fontsize=13, fontweight='bold')
        ax3.legend(loc='lower left', framealpha=0.3, fontsize=9)
        ax3.grid(True, color='#333333', linestyle='--', alpha=0.5)
        ax3.set_ylim(-5, 105)
    
    plt.tight_layout()
    
    brain_chart_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/USDKRW_Detailed_Analysis.png'
    fig.savefig(brain_chart_path, facecolor='#111111', bbox_inches='tight')
    fig.savefig('output/USDKRW_Detailed_Analysis.png', facecolor='#111111', bbox_inches='tight')
    
    print(f"Chart saved to: {brain_chart_path}")
    print("Chart saved to: output/USDKRW_Detailed_Analysis.png")
    
if __name__ == '__main__':
    main()
