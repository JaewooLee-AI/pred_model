#!/usr/bin/env python
# coding: utf-8
"""10YUSB Macro Momentum Master Analysis & Virtual Yield Trajectory

Tests multiple architectural combinations on 10YUSB to find the optimal ROC-AUC model 
for predicting the 50-week future trend, adding VOL_12 dynamic weighting 
and generating a 4-panel premium chart.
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
    print("       10YUSB SYSTEMATIC ALL-FEATURE MASTER ANALYSIS (v2.0)       ")
    print("==================================================================")
    
    # 1. Load Data
    df = pd.read_csv('output/10YUSB.csv', index_col='Date', parse_dates=True)
    df = df.sort_index()
    
    # Forward-fill 10YUSB_Close if missing
    if '10YUSB_Close' in df.columns:
        df['10YUSB_Close'] = df['10YUSB_Close'].ffill()
    else:
        try:
            raw = pd.read_csv('datasets/10yusy_b_d_1980.csv', index_col='Date', parse_dates=True)
            raw_weekly = raw[['Close']].resample('W-FRI').last().rename(columns={'Close':'10YUSB_Close'})
            df = df.join(raw_weekly, how='left')
            df['10YUSB_Close'] = df['10YUSB_Close'].ffill()
        except:
            print("Warning: Could not load 10YUSB_Close.")
            
    # Define Binary Target (Future 50 weeks return > 0)
    df['Future_50w'] = (df['10YUSB_Close'].shift(-50) > df['10YUSB_Close']).astype(int)
    
    # 2. Build Various Ensemble Architectures
    df['TypeA_SP500'] = df[['10YUSB_M1980_F24', '10YUSB_M2000_F24']].mean(axis=1)
    df['TypeB_10YUSB_Basic'] = df['10YUSB_M2000_F12'] * 0.7 + df['10YUSB_M2000_F6'] * 0.3
    df['TypeC_KOSPI_Style'] = df['10YUSB_M1980_F12'] * 0.7 + (100 - df['10YUSB_M1980_F6']) * 0.3
    
    df['Base_M1980_F6'] = df['10YUSB_M1980_F6']
    df['Base_M2000_F12'] = df['10YUSB_M2000_F12']
    
    # 3. Generate Unified 10YUSB v2.0 with Dynamic VOL_12
    # Base "Calm" Model
    calm_score = df['10YUSB_M2000_F12'] * 0.5 + (100 - df['10YUSB_M1980_F6']) * 0.5
    
    # Volatility-Adjusted Dynamic Hybrid (VOL_12)
    feature_list = [
        'Base_M1980_F6', 'Base_M2000_F12', 
        'TypeA_SP500', 'TypeB_10YUSB_Basic', 'TypeC_KOSPI_Style'
    ]
    
    if '10YUSB_VOL_12' in df.columns:
        vol_median = df['10YUSB_VOL_12'].median()
        df['VOL_12_clean'] = df['10YUSB_VOL_12'].fillna(vol_median)
        
        # Panic Model: During high vol (Risk-Off / Bond Buying Panic -> Yields Drop)
        # We increase the weight of Inverse F6 (which is highly responsive to sudden drops)
        panic_score = df['10YUSB_M2000_F12'] * 0.3 + (100 - df['10YUSB_M1980_F6']) * 0.7
        
        # Apply threshold (Threshold = 15% annualized volatility for Bond Yields)
        df['Dynamic_VOL_Adjusted'] = np.where(df['VOL_12_clean'] < 15.0, calm_score, panic_score)
        df['10YUSB_v2'] = df['Dynamic_VOL_Adjusted']
        feature_list.append('Dynamic_VOL_Adjusted')
    else:
        df['10YUSB_v2'] = calm_score
        
    df['10YUSB_v2_Spread'] = (100 - df['10YUSB_M1980_F6']) - df['10YUSB_M2000_F12']
    feature_list.append('10YUSB_v2')
    
    # ROC-AUC Validation
    print("\n[PART 1] ROC-AUC Validation (Predicting Future_50w)")
    print("-" * 75)
    
    eval_df = df[df['10YUSB_Close'].notna() & df['Future_50w'].notna()].copy()
    periods = [
        ("Full 30-Year Era (1995-2025)", eval_df.index.min(), eval_df.index.max()),
        ("Pre-M2000 Era (1995-2007)", "1995-12-23", "2007-12-20"),
        ("Post-M2000 Era (2007-2025)", "2007-12-21", eval_df.index.max()),
        ("Recent Crisis Era (2020-2025)", "2020-01-01", eval_df.index.max())
    ]
    
    # Clean duplicates in feature_list
    feature_list = list(dict.fromkeys(feature_list))
    
    for name, start, end in periods:
        sub = eval_df.loc[start:end]
        n_rows = len(sub)
        if n_rows == 0: continue
        print(f"Period: {name} (N={n_rows})")
        results = []
        for feat in feature_list:
            valid_sub = sub[[feat, 'Future_50w']].dropna()
            n_valid = len(valid_sub)
            if n_valid < 10: continue
            
            y_true = valid_sub['Future_50w']
            y_score = valid_sub[feat] / 100.0
            auc = roc_auc_score(y_true, y_score)
            
            auc_inv = roc_auc_score(y_true, 1 - y_score)
            is_inverted = False
            if auc_inv > auc:
                auc = auc_inv
                is_inverted = True
                
            results.append((feat, auc, is_inverted, n_valid))
            
        results.sort(key=lambda x: x[1], reverse=True)
        for feat, auc, inv, n in results[:5]:
            note = " (Inverted*)" if inv else ""
            print(f"    - {feat:<20} : ROC-AUC = {auc:.4f}{note}")
        print("-" * 75)

    # 4. Generate Future Forecast & Virtual Price Trajectory
    print("\n[PART 2] Generating Future Forecast & Virtual Yield Trajectory...")
    future_df = df.loc['2026-05-29':'2027-05-07'].copy()
    
    # --- Virtual Trajectory Engine ---
    last_known_yield = df['10YUSB_Close'].dropna().iloc[-1] if '10YUSB_Close' in df.columns else 4.5
    
    # Yield scale multiplier (Assume 50 score is neutral, 1 point dev = 0.005 multiplier to base yield)
    future_df['Expected_Weekly_Ret'] = (future_df['10YUSB_v2'] - 50) * 0.0005
    future_df['Cumulative_Multiplier'] = (1 + future_df['Expected_Weekly_Ret']).cumprod()
    future_df['Virtual_10YUSB_Yield'] = last_known_yield * future_df['Cumulative_Multiplier']
    
    future_cols = [
        '10YUSB_M1980_F6', '10YUSB_M1980_F12', '10YUSB_M1980_F24',
        '10YUSB_M2000_F6', '10YUSB_M2000_F12', '10YUSB_M2000_F24',
        '10YUSB_v2', '10YUSB_v2_Spread', 'Virtual_10YUSB_Yield'
    ]
    if '10YUSB_VOL_12' in future_df.columns:
        future_cols.append('10YUSB_VOL_12')
        
    future_forecast = future_df[future_cols].copy()
    future_forecast.to_csv('output/10YUSB_Ensemble_Forecast.csv')
    print(f"Saved {len(future_forecast)} forecast weeks to output/10YUSB_Ensemble_Forecast.csv")
    
    # 5. Premium Plot Generation (4-Panel)
    plt.style.use('dark_background')
    fig, (ax0, ax1, ax2, ax3) = plt.subplots(4, 1, figsize=(15, 20), sharex=True, dpi=300,
                                          gridspec_kw={'height_ratios': [1.5, 1.5, 1, 1]})
    
    c_v2 = '#00f2fe'       # Vibrant Neon Cyan
    c_price = '#f39c12'    # Solid Orange for Yield
    c_anchor = '#2ecc71'   # Emerald Green
    c_oscillator = '#ff4b4b' # Coral Red
    
    # Plot 0: Virtual Yield Trajectory
    ax0.plot(future_df.index, future_df['Virtual_10YUSB_Yield'], color=c_price, linewidth=4, label='10YUSB Virtual Yield Trajectory (Estimated)')
    ax0.set_title('10YUSB Projected Yield Trajectory Engine\n(Derived by accumulating weekly momentum probability vs baseline)', fontsize=16, fontweight='bold', pad=15)
    ax0.set_ylabel('Virtual Yield (%)', fontsize=12)
    ax0.legend(loc='upper left', framealpha=0.3, fontsize=10)
    ax0.grid(True, color='#333333', linestyle='--', alpha=0.5)
    
    # Plot 1: Main v2.0
    ax1.plot(future_df.index, future_df['10YUSB_v2'], color=c_v2, linewidth=3.5, label='10YUSB Dynamic VOL-Adjusted Ensemble (v2.0)', alpha=1.0)
    
    ax1.axhline(60, color='#ff4b4b', linestyle=':', label='Overbought (Yield Up) Ceiling (60+)', alpha=0.6)
    ax1.axhline(40, color='#2ecc71', linestyle=':', label='Oversold (Yield Down) Floor (40-)', alpha=0.6)
    ax1.axhline(50, color='gray', linestyle='--', alpha=0.4)
    
    ax1.set_title('Macro Trend Momentum Score (Probability of Yield Upside)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Momentum Score (%)', fontsize=12)
    ax1.legend(loc='upper right', framealpha=0.3, fontsize=10)
    ax1.grid(True, color='#333333', linestyle='--', alpha=0.5)
    ax1.set_ylim(-5, 105)
    
    # Plot 2: Spread (Acceleration)
    colors = ['#ff4b4b' if x > 0 else '#2ecc71' for x in future_df['10YUSB_v2_Spread']]
    ax2.bar(future_df.index, future_df['10YUSB_v2_Spread'], color=colors, alpha=0.7, width=5, label='10YUSB Acceleration Spread')
    ax2.axhline(0, color='white', linewidth=1, alpha=0.5)
    ax2.set_ylabel('Acceleration (Spread)', fontsize=12)
    ax2.set_title('Momentum Acceleration (Yield-Up vs Yield-Down Pressure)', fontsize=13, fontweight='bold')
    ax2.legend(loc='upper right', framealpha=0.3, fontsize=9)
    ax2.grid(True, color='#333333', linestyle='--', alpha=0.5)
    
    # Plot 3: Volatility Environment
    if '10YUSB_VOL_12' in future_df.columns:
        ax3.plot(future_df.index, future_df['10YUSB_VOL_12'], color='#9b59b6', linewidth=2.5, label='10YUSB_VOL_12 (12-Week Volatility %)')
        ax3.axhline(15, color='white', linestyle='--', alpha=0.5, label='Panic Threshold (15%)')
        ax3.set_ylabel('Volatility (%)', fontsize=12)
        ax3.set_title('Market Volatility Environment (Determines Dynamic Weights)', fontsize=13, fontweight='bold')
        ax3.legend(loc='upper left', framealpha=0.3, fontsize=9)
        ax3.grid(True, color='#333333', linestyle='--', alpha=0.5)
    else:
        # Fallback Components
        ax3.plot(future_df.index, future_df['10YUSB_M2000_F12'], color=c_anchor, label='M2000_F12 (Macro Base Trend Anchor)', alpha=0.8, linewidth=2.0)
        ax3.plot(future_df.index, 100 - future_df['10YUSB_M1980_F6'], color=c_oscillator, label='100 - M1980_F6 (Inverted Short-Term Shock Trigger)', alpha=0.8, linewidth=2.0)
        ax3.axhline(50, color='white', linestyle='--', alpha=0.3)
        ax3.set_ylabel('Component Score (%)', fontsize=12)
        ax3.set_title('Hybrid Component Analysis', fontsize=13, fontweight='bold')
        ax3.legend(loc='lower left', framealpha=0.3, fontsize=9)
        ax3.grid(True, color='#333333', linestyle='--', alpha=0.5)
        ax3.set_ylim(-5, 105)
    
    plt.tight_layout()
    
    brain_chart_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/10YUSB_Detailed_Analysis.png'
    fig.savefig(brain_chart_path, facecolor='#111111', bbox_inches='tight')
    fig.savefig('output/10YUSB_Detailed_Analysis.png', facecolor='#111111', bbox_inches='tight')
    
    print(f"Chart saved to: {brain_chart_path}")
    print("Chart saved to: output/10YUSB_Detailed_Analysis.png")
    
if __name__ == '__main__':
    main()
