#!/usr/bin/env python
# coding: utf-8
"""KOSPI Comprehensive Macro Trend Analysis (v2.1)

Using ALL available features (M1980, M2000, F6, F12, F24) back to 1995.
Introduces a seamless Unified Hybrid Ensemble (v2.1) to run a continuous
30-year backtest and performance evaluation.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import warnings

warnings.filterwarnings('ignore')

def calculate_drawdown(equity_series):
    peaks = equity_series.cummax()
    drawdowns = (equity_series - peaks) / peaks
    return drawdowns.min()

def calculate_sharpe(returns, freq_factor=52):
    if len(returns) < 2 or returns.std() == 0:
        return 0.0
    return (returns.mean() / returns.std()) * np.sqrt(freq_factor)

def run_backtest(close_prices, entries, exits, init_cash=10000.0):
    cash = init_cash
    position = 0.0  # 1.0 means fully invested
    equity = []
    
    for i in range(len(close_prices)):
        price = close_prices.iloc[i]
        
        # Check exit
        if position > 0.0 and exits.iloc[i]:
            cash = position * price
            position = 0.0
        # Check entry
        elif position == 0.0 and entries.iloc[i]:
            position = cash / price
            cash = 0.0
            
        current_val = cash if position == 0.0 else position * price
        equity.append(current_val)
        
    equity_series = pd.Series(equity, index=close_prices.index)
    returns = equity_series.pct_change().dropna()
    
    total_ret = (equity_series.iloc[-1] - init_cash) / init_cash
    max_dd = calculate_drawdown(equity_series)
    sharpe = calculate_sharpe(returns)
    
    return total_ret, max_dd, sharpe, equity_series

def main():
    print("==================================================================")
    print("        KOSPI SYSTEMATIC ALL-FEATURE MASTER ANALYSIS (v2.1)       ")
    print("==================================================================")
    
    # 1. Load Data
    df = pd.read_csv('output/KOSPI.csv', index_col='Date', parse_dates=True)
    df = df.sort_index()
    
    # Keep only unique columns
    df = df.loc[:, ~df.columns.duplicated()]
    
    # Forward-fill KOSPI_Close
    df['KOSPI_Close'] = df['KOSPI_Close'].ffill()
    
    # Define Binary Target (Future 50 weeks return > 0)
    df['Future_50w'] = (df['KOSPI_Close'].shift(-50) > df['KOSPI_Close']).astype(int)
    
    # 2. Build Unified Dynamic Hybrid Ensemble (v2.1)
    # Base "Calm" Model (Standard v2.1)
    calm_score = np.where(
        df['KOSPI_M2000_F12'].isna(),
        df['KOSPI_M1980_F24'] * 0.50 + df['KOSPI_M1980_F12'] * 0.25 + (100 - df['KOSPI_M1980_F6']) * 0.25,
        df['KOSPI_M1980_F24'] * 0.50 + df['KOSPI_M2000_F12'] * 0.25 + (100 - df['KOSPI_M2000_F6']) * 0.25
    )
    
    df['KOSPI_v2'] = calm_score
    
    # --- NEW: Volatility-Adjusted Dynamic Hybrid (VOL_12) ---
    if 'KOSPI_VOL_12' in df.columns:
        vol_median = df['KOSPI_VOL_12'].median()
        df['VOL_12_clean'] = df['KOSPI_VOL_12'].fillna(vol_median)
        
        # Panic Model: High weight on Inverse F6 (Because KOSPI reacts violently and mean-reverts fast)
        panic_score = np.where(
            df['KOSPI_M2000_F12'].isna(),
            df['KOSPI_M1980_F24'] * 0.20 + df['KOSPI_M1980_F12'] * 0.20 + (100 - df['KOSPI_M1980_F6']) * 0.60,
            df['KOSPI_M1980_F24'] * 0.20 + df['KOSPI_M2000_F12'] * 0.20 + (100 - df['KOSPI_M2000_F6']) * 0.60
        )
        # Apply threshold (Threshold = 25% annualized volatility for emerging markets)
        df['Dynamic_VOL_Adjusted'] = np.where(df['VOL_12_clean'] < 25, calm_score, panic_score)
        
        # We will use Dynamic_VOL_Adjusted as the main v2 for forecasting if it exists
        df['KOSPI_v2'] = df['Dynamic_VOL_Adjusted']
    else:
        df['Dynamic_VOL_Adjusted'] = calm_score
        print("Warning: KOSPI_VOL_12 not found. Using standard v2.1")
        
    df['KOSPI_v2_Spread'] = np.where(
        df['KOSPI_M2000_F6'].isna(),
        (100 - df['KOSPI_M1980_F6']) - df['KOSPI_M1980_F24'],
        (100 - df['KOSPI_M2000_F6']) - df['KOSPI_M1980_F24']
    )
    
    # Re-integrate Legacy Combined Ensemble
    df['M1980_Ensemble'] = df[['KOSPI_M1980_F6', 'KOSPI_M1980_F12', 'KOSPI_M1980_F24']].mean(axis=1)
    df['M2000_Ensemble'] = df[['KOSPI_M2000_F6', 'KOSPI_M2000_F12', 'KOSPI_M2000_F24']].mean(axis=1)
    df['Combined_Ensemble'] = np.where(
        df['M2000_Ensemble'].isna(),
        df['M1980_Ensemble'],
        df[['M1980_Ensemble', 'M2000_Ensemble']].mean(axis=1)
    )
    
    # 3. Analyze Historical Predictability (ROC-AUC)
    print("\n[PART 1] Sub-Period ROC-AUC Trend Validation (Predicting Future_50w)")
    print("-" * 75)
    
    eval_df = df[df['KOSPI_Close'].notna() & df['Future_50w'].notna()].copy()
    
    periods = [
        ("Full 30-Year Era (1995-2025)", eval_df.index.min(), eval_df.index.max()),
        ("Pre-M2000 Era (1995-2007)", "1995-12-23", "2007-12-20"),
        ("Post-M2000 Era (2007-2025)", "2007-12-21", eval_df.index.max()),
        ("Recent Modern Era (2020-2025)", "2020-01-01", eval_df.index.max())
    ]
    
    feature_list = [
        'KOSPI_M1980_F6', 'KOSPI_M1980_F12', 'KOSPI_M1980_F24',
        'KOSPI_M2000_F6', 'KOSPI_M2000_F12', 'KOSPI_M2000_F24',
        'Combined_Ensemble', 'KOSPI_v2', 'Dynamic_VOL_Adjusted'
    ]
    
    for name, start, end in periods:
        sub = eval_df.loc[start:end]
        n_rows = len(sub)
        if n_rows == 0:
            continue
        print(f"Period: {name} (N={n_rows})")
        print(f"  Dates: {sub.index.min().date()} to {sub.index.max().date()}")
        for feat in feature_list:
            # Drop NaN rows specifically for this feature to avoid sklearn crash
            valid_sub = sub[[feat, 'Future_50w']].dropna()
            n_valid = len(valid_sub)
            if n_valid < 10:
                # Skip if too few valid rows
                continue
            
            # Some features might be negatively correlated (like M2000_F6 which we know is inverted for KOSPI)
            # We calculate pure AUC. If it is < 0.5, we report the normal AUC but note direction.
            y_true = valid_sub['Future_50w']
            y_score = valid_sub[feat] / 100.0
            auc = roc_auc_score(y_true, y_score)
            
            # Highlight if the feature is short-term and needs inversion
            note = ""
            if "F6" in feat:
                auc_inv = roc_auc_score(y_true, 1 - y_score)
                note = f" (Inverted AUC: {auc_inv:.4f} *)" if auc_inv > auc else ""
                
            print(f"    - {feat:<18} : ROC-AUC = {auc:.4f}{note} (N={n_valid})")
        print("-" * 75)
        
    # 4. Long-Term Backtesting
    print("\n[PART 2] Unified v2.1 Dynamic Strategy Backtesting")
    print("-" * 75)
    
    # Drop rows without Close
    train_df = df[df['KOSPI_Close'].notna()].copy()
    
    # Smooth v2.1 signal
    train_df['KOSPI_v2_Smooth'] = train_df['KOSPI_v2'].rolling(4).mean()
    
    # Trigger parameters optimized historically
    buy_th = 49
    sell_th = 35
    
    # Strategy vs Benchmark
    entries = train_df['KOSPI_v2_Smooth'] > buy_th
    exits = train_df['KOSPI_v2_Smooth'] < sell_th
    
    # Run continuous backtest
    ret_full, max_dd_full, sharpe_full, eq_full = run_backtest(train_df['KOSPI_Close'], entries, exits)
    
    # Buy & Hold Full
    bh_ret_full = (train_df['KOSPI_Close'].iloc[-1] - train_df['KOSPI_Close'].iloc[0]) / train_df['KOSPI_Close'].iloc[0]
    bh_eq_full = (train_df['KOSPI_Close'] / train_df['KOSPI_Close'].iloc[0]) * 10000.0
    bh_max_dd_full = calculate_drawdown(bh_eq_full)
    bh_sharpe_full = calculate_sharpe(bh_eq_full.pct_change().dropna())
    
    print("FULL HISTORICAL PERIOD (1995 - 2026):")
    print(f"  Benchmark (Buy & Hold) Return     : {bh_ret_full:.2%}")
    print(f"  Benchmark Max Drawdown            : {bh_max_dd_full:.2%}")
    print(f"  Benchmark Sharpe Ratio            : {bh_sharpe_full:.2f}")
    print("  " + "."*45)
    print(f"  Unified Hybrid v2.1 Return        : {ret_full:.2%}")
    print(f"  Unified Hybrid v2.1 Max Drawdown   : {max_dd_full:.2%}")
    print(f"  Unified Hybrid v2.1 Sharpe Ratio   : {sharpe_full:.2f}")
    print("-" * 75)
    
    # Recent era backtest (2020-2026)
    recent_df = train_df.loc['2020-01-01':].copy()
    entries_recent = recent_df['KOSPI_v2_Smooth'] > buy_th
    exits_recent = recent_df['KOSPI_v2_Smooth'] < sell_th
    
    ret_recent, max_dd_recent, sharpe_recent, eq_rec = run_backtest(recent_df['KOSPI_Close'], entries_recent, exits_recent)
    
    bh_ret_rec = (recent_df['KOSPI_Close'].iloc[-1] - recent_df['KOSPI_Close'].iloc[0]) / recent_df['KOSPI_Close'].iloc[0]
    bh_eq_rec = (recent_df['KOSPI_Close'] / recent_df['KOSPI_Close'].iloc[0]) * 10000.0
    bh_max_dd_rec = calculate_drawdown(bh_eq_rec)
    bh_sharpe_rec = calculate_sharpe(bh_eq_rec.pct_change().dropna())
    
    print("MODERN CRITICAL PERIOD (2020 - 2026):")
    print(f"  Benchmark (Buy & Hold) Return     : {bh_ret_rec:.2%}")
    print(f"  Benchmark Max Drawdown            : {bh_max_dd_rec:.2%}")
    print(f"  Benchmark Sharpe Ratio            : {bh_sharpe_rec:.2f}")
    print("  " + "."*45)
    print(f"  Unified Hybrid v2.1 Return        : {ret_recent:.2%}")
    print(f"  Unified Hybrid v2.1 Max Drawdown   : {max_dd_recent:.2%}")
    print(f"  Unified Hybrid v2.1 Sharpe Ratio   : {sharpe_recent:.2f}")
    print("="*75)
    
    # 5. Future Predictions June 2026 - May 2027 & Virtual Trajectory
    print("\n[PART 3] Generating Future Forecast & Virtual Price Trajectory...")
    future_df = df.loc['2026-05-29':'2027-05-07'].copy()
    
    # --- Virtual Price Trajectory Engine ---
    # Concept: Trend Score represents upside probability/pressure.
    # We map Score -> Expected Weekly Return.
    # Assume: Score 50 = 0% return. Score 100 = +1.5% weekly return. Score 0 = -1.5% weekly return.
    # This is roughly a multiplier of 0.03% per point deviated from 50.
    last_known_price = train_df['KOSPI_Close'].dropna().iloc[-1]
    
    future_df['Expected_Weekly_Ret'] = (future_df['KOSPI_v2'] - 50) * 0.0003
    future_df['Cumulative_Multiplier'] = (1 + future_df['Expected_Weekly_Ret']).cumprod()
    future_df['Virtual_KOSPI_Price'] = last_known_price * future_df['Cumulative_Multiplier']
    
    # Save the updated Forecast file
    future_cols = [
        'KOSPI_M1980_F6', 'KOSPI_M1980_F12', 'KOSPI_M1980_F24',
        'KOSPI_M2000_F6', 'KOSPI_M2000_F12', 'KOSPI_M2000_F24',
        'Combined_Ensemble', 'KOSPI_v2', 'KOSPI_v2_Spread',
        'Virtual_KOSPI_Price'
    ]
    if 'KOSPI_VOL_12' in future_df.columns:
        future_cols.append('KOSPI_VOL_12')
        
    future_forecast = future_df[future_cols].copy()
    future_forecast.to_csv('output/KOSPI_Ensemble_Forecast.csv')
    print(f"Saved {len(future_forecast)} forecast weeks to output/KOSPI_Ensemble_Forecast.csv")
    
    # 6. Premium Plot Generation (Dark Theme, High Resolution)
    plt.style.use('dark_background')
    fig, (ax0, ax1, ax2, ax3) = plt.subplots(4, 1, figsize=(15, 20), sharex=True, dpi=300,
                                          gridspec_kw={'height_ratios': [1.5, 1.5, 1, 1]})
    
    c_legacy = '#aaaaaa'   # Dotted Muted Gray
    c_v2 = '#00f2fe'       # Vibrant Neon Cyan
    c_price = '#f39c12'    # Solid Orange for Price
    
    # Plot 0: Virtual Price Trajectory
    ax0.plot(future_df.index, future_df['Virtual_KOSPI_Price'], color=c_price, linewidth=4, label='KOSPI Virtual Price Trajectory (Estimated)')
    ax0.set_title('KOSPI Projected Price Trajectory Engine\n(Derived by accumulating weekly momentum probability vs baseline)', fontsize=16, fontweight='bold', pad=15)
    ax0.set_ylabel('Virtual Index Point', fontsize=12)
    ax0.legend(loc='upper left', framealpha=0.3, fontsize=10)
    ax0.grid(True, color='#333333', linestyle='--', alpha=0.5)
    
    # Plot 1: Ensemble Comparison (v2.1 Unified)
    ax1.plot(future_df.index, future_df['Combined_Ensemble'], color=c_legacy, linewidth=2, label='Legacy Macro Ensemble Score', linestyle='--', alpha=0.7)
    ax1.plot(future_df.index, future_df['KOSPI_v2'], color=c_v2, linewidth=3.5, label='KOSPI Dynamic Trend Momentum Score', alpha=1.0)
    
    # Shading the Macro Regimes
    ax1.axvspan(pd.to_datetime('2026-05-29'), pd.to_datetime('2026-08-15'), color='#e74c3c', alpha=0.08, label='Summer Correction')
    ax1.axvspan(pd.to_datetime('2026-08-15'), pd.to_datetime('2026-11-30'), color='#f1c40f', alpha=0.06, label='Rangebound')
    ax1.axvspan(pd.to_datetime('2026-11-30'), pd.to_datetime('2027-01-31'), color='#2ecc71', alpha=0.10, label='Capitulation Floor')
    ax1.axvspan(pd.to_datetime('2027-01-31'), pd.to_datetime('2027-05-07'), color='#00f2fe', alpha=0.12, label='V-Shape Pivot')
    
    ax1.axhline(60, color='#ff4b4b', linestyle=':', label='Ceiling (60+)', alpha=0.6)
    ax1.axhline(40, color='#2ecc71', linestyle=':', label='Floor (40-)', alpha=0.6)
    ax1.axhline(50, color='gray', linestyle='--', alpha=0.4)
    
    ax1.set_title('Macro Trend Momentum Score (Probability of Upside)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Momentum Score (%)', fontsize=12)
    ax1.legend(loc='lower left', framealpha=0.3, fontsize=9)
    ax1.grid(True, color='#333333', linestyle='--', alpha=0.5)
    ax1.set_ylim(-5, 105)
    
    # Plot 2: Acceleration (Spread)
    colors = ['#ff4b4b' if x < 0 else '#2ecc71' for x in future_df['KOSPI_v2_Spread']]
    ax2.bar(future_df.index, future_df['KOSPI_v2_Spread'], color=colors, alpha=0.7, width=5, label='Momentum Acceleration (Score - Anchor)')
    ax2.axhline(0, color='white', linewidth=1, alpha=0.5)
    ax2.set_ylabel('Acceleration', fontsize=12)
    ax2.set_title('Momentum Acceleration & Trigger Spreads', fontsize=13, fontweight='bold')
    ax2.legend(loc='upper right', framealpha=0.3, fontsize=9)
    ax2.grid(True, color='#333333', linestyle='--', alpha=0.5)
    
    # Plot 3: Volatility Environment
    if 'KOSPI_VOL_12' in future_df.columns:
        ax3.plot(future_df.index, future_df['KOSPI_VOL_12'], color='#9b59b6', linewidth=2.5, label='KOSPI_VOL_12 (12-Week Volatility %)')
        ax3.axhline(25, color='white', linestyle='--', alpha=0.5, label='Panic Threshold (25%)')
        ax3.set_ylabel('Volatility (%)', fontsize=12)
        ax3.set_title('Market Volatility Environment', fontsize=13, fontweight='bold')
        ax3.legend(loc='upper left', framealpha=0.3, fontsize=9)
        ax3.grid(True, color='#333333', linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    
    # Save chart
    brain_chart_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/KOSPI_Ensemble_Analysis.png'
    fig.savefig(brain_chart_path, facecolor='#111111', bbox_inches='tight')
    fig.savefig('output/KOSPI_Ensemble_Analysis.png', facecolor='#111111', bbox_inches='tight')
    
    print(f"Chart saved to: {brain_chart_path}")
    print("Chart saved to: output/KOSPI_Ensemble_Analysis.png")
    
    print("\n==================================================================")
    print("                  KOSPI MASTER ANALYSIS COMPLETED                 ")
    print("==================================================================")

if __name__ == '__main__':
    main()
