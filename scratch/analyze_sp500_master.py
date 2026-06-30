#!/usr/bin/env python
# coding: utf-8
"""S&P 500 Comprehensive Macro Momentum Analysis (v2.0)

Tests multiple architectural combinations (Trend Following, Hybrid, Inverted)
on S&P 500 to find the absolute optimal ROC-AUC model for predicting the 50-week future trend.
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
    print("       S&P 500 SYSTEMATIC ALL-FEATURE MASTER ANALYSIS (v2.0)      ")
    print("==================================================================")
    
    # 1. Load Data
    df = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)
    df = df.sort_index()
    
    # Forward-fill SP500_Close if missing
    if 'SP500_Close' in df.columns:
        df['SP500_Close'] = df['SP500_Close'].ffill()
    else:
        print("Warning: SP500_Close column not found. Trying to fallback...")
        
    # Define Binary Target (Future 50 weeks return > 0)
    df['Future_50w'] = (df['SP500_Close'].shift(-50) > df['SP500_Close']).astype(int)
    
    # 2. Build Various Ensemble Architectures
    
    # Baseline Features
    df['Base_M1980_F6'] = df['SP500_M1980_F6']
    df['Base_M1980_F12'] = df['SP500_M1980_F12']
    df['Base_M1980_F24'] = df['SP500_M1980_F24']
    df['Base_M2000_F6'] = df['SP500_M2000_F6']
    df['Base_M2000_F12'] = df['SP500_M2000_F12']
    df['Base_M2000_F24'] = df['SP500_M2000_F24']
    
    # Legacy v1.0 Style (Simple Trend Following Spread)
    # Using M1980_F24 as anchor and (F6 - F24) as acceleration
    df['Legacy_v1_0'] = df['SP500_M1980_F24'] + (df['SP500_M1980_F6'] - df['SP500_M1980_F24']) * 0.5
    
    # Simple Averages (Pure Ensembles)
    df['Ensemble_1980_All'] = df[['SP500_M1980_F6', 'SP500_M1980_F12', 'SP500_M1980_F24']].mean(axis=1)
    df['Ensemble_2000_All'] = df[['SP500_M2000_F6', 'SP500_M2000_F12', 'SP500_M2000_F24']].mean(axis=1)
    
    # Hybrid Type A (M1980 Long Term + M2000 Mid Term)
    df['Hybrid_A'] = df['SP500_M1980_F24'] * 0.6 + df['SP500_M2000_F12'] * 0.4
    
    # Hybrid Type B (F24 Heavy + F6 Forward Trigger) -> Pure Trend Following
    df['Hybrid_B'] = df['SP500_M1980_F24'] * 0.5 + df['SP500_M1980_F12'] * 0.3 + df['SP500_M1980_F6'] * 0.2
    
    # Hybrid Type C (KOSPI Style: F24 Heavy + F6 Inverse Trigger)
    df['Hybrid_C_KOSPI_Style'] = df['SP500_M1980_F24'] * 0.5 + df['SP500_M1980_F12'] * 0.3 + (100 - df['SP500_M1980_F6']) * 0.2
    
    # Hybrid Type D (M2000 Heavy + F6 Inverse Trigger) -> Often good for recent erratic markets
    df['Hybrid_D'] = df['SP500_M2000_F24'] * 0.5 + df['SP500_M2000_F12'] * 0.3 + (100 - df['SP500_M2000_F6']) * 0.2
    
    # Cross-Era Synergy (Our previous best v2.0: ROC-AUC 0.7028 in recent era)
    df['Hybrid_Cross_Era'] = df['SP500_M1980_F24'] * 0.4 + df['SP500_M2000_F24'] * 0.4 + df['SP500_M1980_F6'] * 0.2
    
    # --- NEW: Volatility-Adjusted Dynamic Hybrid (VOL_12) ---
    # Concept: 
    # If market is calm (VOL_12 < 20), rely heavily on long-term anchors (Trend Following).
    # If market is panicking (VOL_12 >= 20), increase reliance on short-term F6 triggers and penalize score.
    if 'SP500_VOL_12' in df.columns:
        # Fill missing early volatility with median to avoid NaNs dropping data
        vol_median = df['SP500_VOL_12'].median()
        df['VOL_12_clean'] = df['SP500_VOL_12'].fillna(vol_median)
        
        # Dynamic Weighting Logic
        # Calm: 80% F24 Anchor + 20% F6
        calm_score = df['SP500_M1980_F24'] * 0.4 + df['SP500_M2000_F24'] * 0.4 + df['SP500_M1980_F6'] * 0.2
        # Panic: 40% F24 Anchor + 60% F6 (React faster to shock)
        panic_score = df['SP500_M1980_F24'] * 0.2 + df['SP500_M2000_F24'] * 0.2 + df['SP500_M1980_F6'] * 0.6
        
        # Apply conditional
        df['Dynamic_VOL_Adjusted'] = np.where(df['VOL_12_clean'] < 20, calm_score, panic_score)
        
        # Another approach: Continuous Penalty based on Volatility (Volatility Tax)
        # For every 1% of volatility above 15%, subtract 1 point from momentum score
        vol_tax = np.maximum(0, df['VOL_12_clean'] - 15)
        df['Hybrid_VOL_Taxed'] = df['Hybrid_Cross_Era'] - vol_tax
    else:
        df['Dynamic_VOL_Adjusted'] = df['Hybrid_Cross_Era']
        df['Hybrid_VOL_Taxed'] = df['Hybrid_Cross_Era']
        print("Warning: SP500_VOL_12 not found. Skipping Vol-adjusted models.")
    
    # 3. Analyze Historical Predictability (ROC-AUC)
    print("\n[PART 1] ROC-AUC Validation (Predicting Future_50w)")
    print("-" * 75)
    
    eval_df = df[df['SP500_Close'].notna() & df['Future_50w'].notna()].copy()
    
    periods = [
        ("Full 30-Year Era (1995-2025)", eval_df.index.min(), eval_df.index.max()),
        ("Pre-M2000 Era (1995-2007)", "1995-12-23", "2007-12-20"),
        ("Post-M2000 Era (2007-2025)", "2007-12-21", eval_df.index.max()),
        ("Recent Modern Era (2020-2025)", "2020-01-01", eval_df.index.max())
    ]
    
    feature_list = [
        'Base_M1980_F6', 'Base_M1980_F12', 'Base_M1980_F24',
        'Base_M2000_F6', 'Base_M2000_F12', 'Base_M2000_F24',
        'Legacy_v1_0', 'Ensemble_1980_All', 'Ensemble_2000_All',
        'Hybrid_A', 'Hybrid_B', 'Hybrid_C_KOSPI_Style', 'Hybrid_D', 
        'Hybrid_Cross_Era', 'Dynamic_VOL_Adjusted', 'Hybrid_VOL_Taxed'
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
            
            # Check inverted AUC
            auc_inv = roc_auc_score(y_true, 1 - y_score)
            is_inverted = False
            if auc_inv > auc:
                auc = auc_inv
                is_inverted = True
                
            results.append((feat, auc, is_inverted, n_valid))
            
        # Sort by best AUC
        results.sort(key=lambda x: x[1], reverse=True)
        
        for feat, auc, inv, n in results[:7]: # Show top 7
            note = " (Inverted*)" if inv else ""
            print(f"    - {feat:<22} : ROC-AUC = {auc:.4f}{note}")
        print("-" * 75)

    # 4. Generate Unified SP500 v2.0
    # Replace old v2 with the new Dynamic_VOL_Adjusted model
    if 'Dynamic_VOL_Adjusted' in df.columns:
        df['SP500_v2'] = df['Dynamic_VOL_Adjusted']
    else:
        df['SP500_v2'] = df['Hybrid_Cross_Era']
        
    df['SP500_v2_Spread'] = df['SP500_M1980_F6'] - ((df['SP500_M1980_F24'] + df['SP500_M2000_F24']) / 2)
    
    # Generate Future Forecast (June 2026 - May 2027) & Virtual Trajectory
    print("\n[PART 2] Generating Future Forecast & Virtual Price Trajectory...")
    future_df = df.loc['2026-05-29':'2027-05-07'].copy()
    
    # --- Virtual Price Trajectory Engine ---
    last_known_price = df['SP500_Close'].dropna().iloc[-1] if 'SP500_Close' in df.columns else 5000.0
    
    future_df['Expected_Weekly_Ret'] = (future_df['SP500_v2'] - 50) * 0.0003
    future_df['Cumulative_Multiplier'] = (1 + future_df['Expected_Weekly_Ret']).cumprod()
    future_df['Virtual_SP500_Price'] = last_known_price * future_df['Cumulative_Multiplier']
    
    future_cols = [
        'SP500_M1980_F6', 'SP500_M1980_F12', 'SP500_M1980_F24',
        'SP500_M2000_F6', 'SP500_M2000_F12', 'SP500_M2000_F24',
        'SP500_v2', 'SP500_v2_Spread', 'Virtual_SP500_Price'
    ]
    if 'SP500_VOL_12' in future_df.columns:
        future_cols.append('SP500_VOL_12')
        
    future_forecast = future_df[future_cols].copy()
    future_forecast.to_csv('output/SP500_Ensemble_Forecast_Detailed.csv')
    print(f"Saved {len(future_forecast)} forecast weeks to output/SP500_Ensemble_Forecast_Detailed.csv")
    
    # 6. Premium Plot Generation (Dark Theme, High Resolution)
    plt.style.use('dark_background')
    fig, (ax0, ax1, ax2, ax3) = plt.subplots(4, 1, figsize=(15, 20), sharex=True, dpi=300,
                                          gridspec_kw={'height_ratios': [1.5, 1.5, 1, 1]})
    
    c_v2 = '#f1c40f'       # Vibrant Yellow/Gold for S&P 500
    c_price = '#f39c12'    # Solid Orange for Price
    c_anchor = '#3498db'   # Bright Blue
    c_trigger = '#e74c3c'  # Crimson Red
    
    # Plot 0: Virtual Price Trajectory
    ax0.plot(future_df.index, future_df['Virtual_SP500_Price'], color=c_price, linewidth=4, label='S&P 500 Virtual Price Trajectory (Estimated)')
    ax0.set_title('S&P 500 Projected Price Trajectory Engine\n(Derived by accumulating weekly momentum probability vs baseline)', fontsize=16, fontweight='bold', pad=15)
    ax0.set_ylabel('Virtual Index Point', fontsize=12)
    ax0.legend(loc='upper left', framealpha=0.3, fontsize=10)
    ax0.grid(True, color='#333333', linestyle='--', alpha=0.5)
    
    # Plot 1: Main v2.0
    ax1.plot(future_df.index, future_df['SP500_v2'], color=c_v2, linewidth=3.5, label='S&P 500 Dynamic VOL-Adjusted Ensemble (v2.0)', alpha=1.0)
    
    # Highlight macro inflections based on trend (Example ranges for illustration)
    ax1.axhline(60, color='#2ecc71', linestyle=':', label='Strong Bull Zone (60+)', alpha=0.6)
    ax1.axhline(40, color='#e74c3c', linestyle=':', label='Bear Risk Zone (40-)', alpha=0.6)
    ax1.axhline(50, color='gray', linestyle='--', alpha=0.4)
    
    ax1.set_title('Macro Trend Momentum Score (Probability of Upside)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Momentum Score (%)', fontsize=12)
    ax1.legend(loc='upper left', framealpha=0.3, fontsize=10)
    ax1.grid(True, color='#333333', linestyle='--', alpha=0.5)
    ax1.set_ylim(-5, 105)
    
    # Plot 2: Acceleration (Spread)
    colors = ['#2ecc71' if x > 0 else '#e74c3c' for x in future_df['SP500_v2_Spread']]
    ax2.bar(future_df.index, future_df['SP500_v2_Spread'], color=colors, alpha=0.7, width=5, label='S&P 500 Acceleration Spread (F6 - F24)')
    ax2.axhline(0, color='white', linewidth=1, alpha=0.5)
    ax2.set_ylabel('Acceleration (Spread)', fontsize=12)
    ax2.set_title('Momentum Acceleration (Bullish vs Bearish Pressure)', fontsize=13, fontweight='bold')
    ax2.legend(loc='upper right', framealpha=0.3, fontsize=9)
    ax2.grid(True, color='#333333', linestyle='--', alpha=0.5)
    
    # Plot 3: Volatility Environment
    if 'SP500_VOL_12' in future_df.columns:
        ax3.plot(future_df.index, future_df['SP500_VOL_12'], color='#9b59b6', linewidth=2.5, label='SP500_VOL_12 (12-Week Volatility %)')
        ax3.axhline(20, color='white', linestyle='--', alpha=0.5, label='Panic Threshold (20%)')
        ax3.set_ylabel('Volatility (%)', fontsize=12)
        ax3.set_title('Market Volatility Environment (Determines Dynamic Weights)', fontsize=13, fontweight='bold')
        ax3.legend(loc='upper left', framealpha=0.3, fontsize=9)
        ax3.grid(True, color='#333333', linestyle='--', alpha=0.5)
    else:
        # Fallback to Components if VOL is missing
        hybrid_anchor = (future_df['SP500_M1980_F24'] + future_df['SP500_M2000_F24']) / 2
        ax3.plot(future_df.index, hybrid_anchor, color=c_anchor, label='Cross-Era F24 Average (Base Trend Anchor)', alpha=0.8, linewidth=2.0)
        ax3.plot(future_df.index, future_df['SP500_M1980_F6'], color=c_trigger, label='M1980_F6 (Forward Short-Term Momentum Trigger)', alpha=0.8, linewidth=2.0)
        ax3.axhline(50, color='white', linestyle='--', alpha=0.3)
        ax3.set_ylabel('Component Score (%)', fontsize=12)
        ax3.set_title('Hybrid Component Analysis (Anchor vs Trigger)', fontsize=13, fontweight='bold')
        ax3.legend(loc='lower right', framealpha=0.3, fontsize=9)
        ax3.grid(True, color='#333333', linestyle='--', alpha=0.5)
        ax3.set_ylim(-5, 105)
    
    plt.tight_layout()
    
    brain_chart_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/SP500_Detailed_Analysis_v2.png'
    fig.savefig(brain_chart_path, facecolor='#111111', bbox_inches='tight')
    fig.savefig('output/SP500_Detailed_Analysis_v2.png', facecolor='#111111', bbox_inches='tight')
    
    print(f"Chart saved to: {brain_chart_path}")
    print("Chart saved to: output/SP500_Detailed_Analysis_v2.png")
    
if __name__ == '__main__':
    main()
