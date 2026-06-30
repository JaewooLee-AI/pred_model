#!/usr/bin/env python
# coding: utf-8
"""
Auto-Master Analyzer (Auto-ML)
Dynamically evaluates all ensemble combinations for a given asset,
selects the best model based on ROC-AUC, and renders a 4-panel trajectory chart.
Usage: python scratch/auto_master_analyzer.py <ASSET_NAME>
Example: python scratch/auto_master_analyzer.py SP500
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import warnings

warnings.filterwarnings('ignore')

def main():
    parser = argparse.ArgumentParser(description="Auto-ML Master Analyzer for any given asset.")
    parser.add_argument("asset", type=str, help="Name of the asset (e.g., SP500, KOSPI, WTI)")
    args = parser.parse_args()
    
    asset = args.asset.upper()
    filepath = f"output/{asset}.csv"
    
    print("==================================================================")
    print(f"       {asset} SYSTEMATIC AUTO-MASTER ANALYSIS (v4.0)       ")
    print("==================================================================")
    
    if not os.path.exists(filepath):
        print(f"Error: {filepath} not found.")
        sys.exit(1)
        
    df = pd.read_csv(filepath, index_col='Date', parse_dates=True)
    df = df.sort_index()
    
    close_col = f'{asset}_Close' if f'{asset}_Close' in df.columns else 'Close'
    if close_col not in df.columns:
        print(f"Error: No close price column found for {asset}.")
        sys.exit(1)
        
    df[close_col] = df[close_col].ffill()
    df['Future_50w'] = (df[close_col].shift(-50) > df[close_col]).astype(int)
    
    # 1. Feature Generation Space
    features = {}
    f6_1980 = f'{asset}_M1980_F6'
    f12_2000 = f'{asset}_M2000_F12'
    f24_1980 = f'{asset}_M1980_F24'
    f24_2000 = f'{asset}_M2000_F24'
    
    if f6_1980 in df.columns: features['F6'] = df[f6_1980]
    if f12_2000 in df.columns: features['F12'] = df[f12_2000]
    if f24_1980 in df.columns and f24_2000 in df.columns:
        features['TypeA(Long_Trend)'] = df[[f24_1980, f24_2000]].mean(axis=1)
        
    if 'F6' in features and 'F12' in features:
        features['Combo_Long'] = features['F6'] * 0.8 + features['F12'] * 0.2
        features['Combo_Inverse'] = (100 - features['F6']) * 0.7 + features['F12'] * 0.3
        
    if not features:
        print(f"Error: No valid M1980/M2000 deep learning features found in {filepath}")
        sys.exit(1)
        
    for name, s in features.items():
        df[f'Auto_{name}'] = s
        
    # 2. Auto-ML Evaluation (Recent 5 years: 2020-01-01 ~)
    print("\n[PART 1] Auto-ML Evaluation (ROC-AUC 2020-2025)")
    print("-" * 75)
    
    eval_df = df[df[close_col].notna() & df['Future_50w'].notna()].copy()
    sub = eval_df.loc['2020-01-01':]
    
    if len(sub) < 10:
        print("Warning: Not enough recent data for robust Auto-ML evaluation. Using full history.")
        sub = eval_df
        
    results = []
    for f_name in features.keys():
        valid = sub[[close_col, 'Future_50w', f'Auto_{f_name}']].dropna()
        if len(valid) < 10: continue
            
        y_true = valid['Future_50w']
        y_score = valid[f'Auto_{f_name}'] / 100.0
        
        auc = roc_auc_score(y_true, y_score)
        is_inverted = False
        
        if roc_auc_score(y_true, 1 - y_score) > auc:
            auc = roc_auc_score(y_true, 1 - y_score)
            is_inverted = True
            
        results.append({
            'name': f_name,
            'auc': auc,
            'inverted': is_inverted
        })
        
    if not results:
        print("Error: Could not compute AUC for any feature.")
        sys.exit(1)
        
    results.sort(key=lambda x: x['auc'], reverse=True)
    best_model = results[0]
    
    for r in results:
        note = " (Inverted)" if r['inverted'] else ""
        mark = "⭐ BEST" if r == best_model else ""
        print(f"    - {r['name']:<20} : ROC-AUC = {r['auc']:.4f}{note}  {mark}")
    print("-" * 75)
    
    # 3. Trajectory Engine Construction
    print(f"\n[PART 2] Constructing Trajectory Engine using {best_model['name']}")
    
    best_series = df[f"Auto_{best_model['name']}"]
    if best_model['inverted']:
        df['Auto_Master_Score'] = 100 - best_series
        print(f"[*] Logic Inverted. Score naturally flipped for {asset} defense mechanism.")
    else:
        df['Auto_Master_Score'] = best_series
        
    # Dynamic Scaling based on Volatility
    vol_col = f'{asset}_VOL_12'
    if vol_col in df.columns:
        vol_median = df[vol_col].median()
        # Scale multiplier relative to volatility. Baseline median vol is approx 10-15%.
        multiplier = 0.00015 * (vol_median / 10.0) 
        print(f"[*] Dynamic Multiplier set to {multiplier:.6f} based on median VOL_12 ({vol_median:.2f}%)")
    else:
        multiplier = 0.0002 # Fallback generic multiplier
        print("[*] VOL_12 not found. Using static generic multiplier (0.0002).")
        
    # Calculate Spread (Momentum Acceleration)
    if 'F6' in features and 'F12' in features:
        if best_model['inverted']:
            df['Auto_Spread'] = (100 - features['F6']) - features['F12']
        else:
            df['Auto_Spread'] = features['F6'] - features['F12']
    else:
        df['Auto_Spread'] = 0
        
    future_df = df.loc['2026-05-29':'2027-05-07'].copy()
    last_known_price = df[close_col].dropna().iloc[-1]
    
    future_df['Expected_Weekly_Ret'] = (future_df['Auto_Master_Score'] - 50) * multiplier
    future_df['Cumulative_Multiplier'] = (1 + future_df['Expected_Weekly_Ret']).cumprod()
    future_df['Virtual_Price'] = last_known_price * future_df['Cumulative_Multiplier']
    
    # Save Forecast
    out_cols = [c for c in future_df.columns if c.startswith('Auto_') or c in ['Virtual_Price', vol_col]]
    future_forecast = future_df[out_cols].copy()
    csv_path = f'output/{asset}_AutoMaster_Forecast.csv'
    future_forecast.to_csv(csv_path)
    print(f"[*] Saved forecast to {csv_path}")
    
    # 4. Premium 4-Panel Render
    plt.style.use('dark_background')
    fig, (ax0, ax1, ax2, ax3) = plt.subplots(4, 1, figsize=(15, 20), sharex=True, dpi=300,
                                          gridspec_kw={'height_ratios': [1.5, 1.5, 1, 1]})
    
    c_v2 = '#00f2fe'       
    c_price = '#f39c12'    
    c_anchor = '#2ecc71'   
    c_oscillator = '#ff4b4b' 
    
    # Plot 0: Virtual Price Trajectory
    ax0.plot(future_df.index, future_df['Virtual_Price'], color=c_price, linewidth=4, label=f'{asset} Virtual Trajectory')
    inv_str = "(Inverted Defense)" if best_model['inverted'] else "(Long Momentum)"
    ax0.set_title(f'[{asset}] Auto-ML Selected Trajectory | Best Logic: {best_model["name"]} {inv_str} | AUC: {best_model["auc"]:.4f}', fontsize=16, fontweight='bold', pad=15)
    ax0.set_ylabel('Virtual Price', fontsize=12)
    ax0.legend(loc='upper left', framealpha=0.3)
    ax0.grid(True, color='#333333', linestyle='--', alpha=0.5)
    
    # Plot 1: Master Score
    ax1.plot(future_df.index, future_df['Auto_Master_Score'], color=c_v2, linewidth=3.5, label='Auto-Master Engine Score')
    ax1.axhline(60, color='#ff4b4b', linestyle=':', label='Overbought Ceiling (60+)', alpha=0.6)
    ax1.axhline(40, color='#2ecc71', linestyle=':', label='Oversold Floor (40-)', alpha=0.6)
    ax1.axhline(50, color='gray', linestyle='--', alpha=0.4)
    ax1.set_title('Auto-Selected Macro Trend Score (Probability of Upside)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Score (%)', fontsize=12)
    ax1.legend(loc='upper right', framealpha=0.3)
    ax1.grid(True, color='#333333', linestyle='--', alpha=0.5)
    ax1.set_ylim(-5, 105)
    
    # Plot 2: Spread (Acceleration)
    colors = ['#ff4b4b' if x > 0 else '#2ecc71' for x in future_df['Auto_Spread']]
    ax2.bar(future_df.index, future_df['Auto_Spread'], color=colors, alpha=0.7, width=5, label=f'{asset} Acceleration Spread')
    ax2.axhline(0, color='white', linewidth=1, alpha=0.5)
    ax2.set_ylabel('Acceleration', fontsize=12)
    ax2.set_title('Momentum Acceleration Pressure', fontsize=13, fontweight='bold')
    ax2.legend(loc='upper right', framealpha=0.3)
    ax2.grid(True, color='#333333', linestyle='--', alpha=0.5)
    
    # Plot 3: Volatility Environment
    if vol_col in future_df.columns:
        ax3.plot(future_df.index, future_df[vol_col], color='#9b59b6', linewidth=2.5, label=f'{vol_col} (12-Week Volatility %)')
        if 'vol_median' in locals():
            ax3.axhline(vol_median, color='white', linestyle='--', alpha=0.5, label=f'Median Baseline ({vol_median:.1f}%)')
        ax3.set_ylabel('Volatility (%)', fontsize=12)
        ax3.set_title('Market Volatility Environment', fontsize=13, fontweight='bold')
        ax3.legend(loc='upper left', framealpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'VOL_12 Feature Not Available', horizontalalignment='center', verticalalignment='center', transform=ax3.transAxes)
    ax3.grid(True, color='#333333', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    
    out_img = f'output/{asset}_AutoMaster_Analysis.png'
    fig.savefig(out_img, facecolor='#111111', bbox_inches='tight')
    
    print(f"[*] Chart successfully rendered and saved to: {out_img}")
    print("==================================================================")
    
if __name__ == '__main__':
    main()
