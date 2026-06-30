#!/usr/bin/env python
# coding: utf-8
"""
Two-Track Master Analyzer (V12 - CSV Export Added)
Combines RF Ensemble, Single Best Model, and High-Resolution Daily Overlays.
Exports the plotting data to a CSV file for deep research.
"""

import os
import sys
import argparse
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
import warnings

warnings.filterwarnings('ignore')
plt.style.use('default') # Use white background

RAW_MAPPING = {
    'SP500': '^spx_d_1980.csv',
    'KOSPI': '^kospi_d_1980.csv',
    'DX': '^dx_d_1980.csv',
    '10YUSB': '^10yusb_d_1980.csv',
    'WTI': '^wti_d_1980.csv',
    'GOLD': '^gold_d_1980.csv',
    'USDJPY': '^usdjpy_d_1980.csv',
    'USDKRW': 'usdkrw_d_1980.csv',
    'NASDAQ': '^ndx_d_1980.csv'
}

def main():
    parser = argparse.ArgumentParser(description="Two-Track Master Analyzer")
    parser.add_argument("asset", type=str, help="Asset name (e.g., SP500)")
    parser.add_argument("--start", type=str, default="2019-01-01", help="Start date for PLOTTING")
    parser.add_argument("--end", type=str, default=None, help="End date for PLOTTING")
    parser.add_argument("--eval_start", type=str, default="2020-01-01", help="Start date for EVALUATION")
    args = parser.parse_args()
    
    asset = args.asset.upper()
    filepath = f"output/{asset}.csv"
    
    print("==================================================================")
    print(f"       {asset} TWO-TRACK MASTER (Daily Res / Dual View / CSV) ")
    print("==================================================================")
    
    if not os.path.exists(filepath):
        print(f"Error: {filepath} not found.")
        sys.exit(1)
        
    df = pd.read_csv(filepath, index_col='Date', parse_dates=True)
    df = df.sort_index()
    
    raw_file = RAW_MAPPING.get(asset, f"^{asset.lower()}_d_1980.csv")
    raw_path = f"datasets/{raw_file}"
    if not os.path.exists(raw_path):
        print(f"Error: Raw data {raw_path} not found.")
        sys.exit(1)
        
    # 1. Load Daily Raw Data
    raw = pd.read_csv(raw_path, index_col=0, parse_dates=True)
    raw['MA40'] = raw['Close'].rolling(window=40).mean()
    
    if 'VOL_4_Close' in raw.columns:
        raw['Real_Vol'] = raw['VOL_4_Close']
    elif f'{asset}_VOL_12_Close' in raw.columns:
        raw['Real_Vol'] = raw[f'{asset}_VOL_12_Close']
    else:
        raw['Real_Vol'] = np.nan
        
    # Group weekly for AI targeting
    week = [g for n, g in raw.groupby(pd.Grouper(freq='W'))]
    df_date, df_close = [], []
    for d in week:
        if len(d) > 0:
            dt = d.index.max()
            df_date.append(dt)
            df_close.append(d['Close'][dt])
            
    weekly_raw = pd.DataFrame({'Weekly_Close': df_close}, index=df_date)
    df = df.join(weekly_raw[['Weekly_Close']], how='left')
    df['Target'] = (df['Weekly_Close'].shift(-50) > df['Weekly_Close']).astype(int)
    
    # 2. Prepare Base Features for RF (F12, F24 and their yields)
    feature_dict = {}
    if f'{asset}_M1980_F12' in df.columns: feature_dict['80_F12'] = df[f'{asset}_M1980_F12']
    if f'{asset}_M2000_F12' in df.columns: feature_dict['00_F12'] = df[f'{asset}_M2000_F12']
    if f'{asset}_M1980_F24' in df.columns: feature_dict['80_F24'] = df[f'{asset}_M1980_F24']
    if f'{asset}_M2000_F24' in df.columns: feature_dict['00_F24'] = df[f'{asset}_M2000_F24']
    
    if '80_F12' in feature_dict and '80_F24' in feature_dict:
        feature_dict['80_Yield'] = feature_dict['80_F12'] - feature_dict['80_F24']
    if '00_F12' in feature_dict and '00_F24' in feature_dict:
        feature_dict['00_Yield'] = feature_dict['00_F12'] - feature_dict['00_F24']
    if '80_F12' in feature_dict and '00_F24' in feature_dict:
        feature_dict['Cross_A'] = feature_dict['80_F12'] - feature_dict['00_F24']
    if '00_F12' in feature_dict and '80_F24' in feature_dict:
        feature_dict['Cross_B'] = feature_dict['00_F12'] - feature_dict['80_F24']
        
    # Calculate Modifiers and Filters (NOT in RF features)
    if '80_F12' in feature_dict and '00_F12' in feature_dict:
        df['F12_Clash'] = (df[f'{asset}_M1980_F12'] - df[f'{asset}_M2000_F12']).abs()
        df['F12_Deriv'] = df['F12_Clash'] - df['F12_Clash'].shift(5)
    else:
        df['F12_Deriv'] = 0.0
        
    if f'{asset}_M1980_F6' in df.columns and f'{asset}_M2000_F6' in df.columns:
        df['F6_Clash'] = (df[f'{asset}_M1980_F6'] - df[f'{asset}_M2000_F6']).abs()
        df['F6_Clash_Deriv'] = df['F6_Clash'] - df['F6_Clash'].shift(5)
    else:
        df['F6_Clash'] = 0.0
        df['F6_Clash_Deriv'] = 0.0
        
    # Deep Think: 2-Week Momentum (Compare to 2 weeks ago, simulating 10-day short term shock)
    if f'{asset}_M1980_F12' in df.columns and f'{asset}_M1980_F24' in df.columns:
        df['1980_Yield_Raw'] = df[f'{asset}_M1980_F12'] - df[f'{asset}_M1980_F24']
        df['V_1980'] = df['1980_Yield_Raw'] - df['1980_Yield_Raw'].shift(2)
    else:
        df['1980_Yield_Raw'] = 0.0
        df['V_1980'] = 0.0
        
    if f'{asset}_M2000_F12' in df.columns and f'{asset}_M2000_F24' in df.columns:
        df['2000_Yield_Raw'] = df[f'{asset}_M2000_F12'] - df[f'{asset}_M2000_F24']
        df['V_2000'] = df['2000_Yield_Raw'] - df['2000_Yield_Raw'].shift(2)
    else:
        df['2000_Yield_Raw'] = 0.0
        df['V_2000'] = 0.0
        
    df['Crash_Index'] = df['V_1980'] - df['V_2000']
    feat_df = pd.DataFrame(feature_dict)
    valid_mask = feat_df.notna().all(axis=1) & df['Target'].notna() & df['Weekly_Close'].notna()
    eval_df = df[valid_mask].loc[args.eval_start:].copy()
    
    # =========================================================
    # TRACK 1: Single Best Model
    # =========================================================
    results = []
    for f_name, series in feature_dict.items():
        valid_sub = eval_df[['Target']].copy()
        valid_sub['Score'] = series.loc[valid_sub.index]
        y_true = valid_sub['Target']
        y_score = valid_sub['Score'] / 100.0
        auc = roc_auc_score(y_true, y_score)
        is_inverted = False
        if roc_auc_score(y_true, 1 - y_score) > auc:
            auc = roc_auc_score(y_true, 1 - y_score)
            is_inverted = True
        results.append({'name': f_name, 'auc': auc, 'inverted': is_inverted, 'series': series})
        
    results.sort(key=lambda x: x['auc'], reverse=True)
    best_model = results[0]
    df['Best_Score'] = 100 - best_model['series'] if best_model['inverted'] else best_model['series']
    print(f"[*] Single Best Model: {best_model['name']} | AUC: {best_model['auc']:.4f}")

    # =========================================================
    # TRACK 2: RF Ensemble Blending
    # =========================================================
    X_train = feat_df[valid_mask].loc[args.eval_start:]
    y_train = eval_df['Target']
    rf = RandomForestClassifier(n_estimators=100, max_depth=4, random_state=42)
    rf.fit(X_train, y_train)
    
    importances = rf.feature_importances_
    blend_info = []
    
    # Step 1: Base Score from RF
    X_all = feat_df.ffill().fillna(0)
    base_score = rf.predict_proba(X_all)[:, 1] * 100.0
    
    # Step 2: Momentum Multiplier (F12 Deriv)
    multiplier = np.where(df['F12_Deriv'].abs() >= 20, 1.15, 1.0)
    blended = np.clip(base_score * multiplier, 0, 100)
    
    # Step 3: F6 Circuit Breaker (Tightened)
    # Cutoff if F6 spread > 10 OR F6 derivative > 5 (sudden widening)
    cutoff_mask = (df['F6_Clash'] >= 10) | (df['F6_Clash_Deriv'] >= 5)
    blended = np.where(cutoff_mask, np.minimum(blended, 40.0), blended)
    
    df['Blend_Score'] = blended
    
    for name, imp in zip(X_train.columns, importances):
        if imp > 0.05: # Only show features with > 5% importance to keep legend clean
            blend_info.append(f"{name}:{imp*100:.0f}%")
        
    y_true_all = df[valid_mask]['Target']
    y_score_all = df.loc[valid_mask, 'Blend_Score'] / 100.0
    rf_auc = roc_auc_score(y_true_all, y_score_all)
    # Don't invert final hierarchical score as it messes up the hardcoded cutoff logic
    
    print(f"[*] Hierarchical Blend : AUC: {rf_auc:.4f} | Base Weights: {', '.join(blend_info)}")
    
    # AI Volatility and Velocity (computed weekly)
    vol_features = [c for c in df.columns if 'VOL' in c and 'F6' in c and 'Close' not in c]
    df['AI_Volatility_Score'] = df[vol_features].mean(axis=1) if vol_features else 0.0
    df['Velocity'] = df['Blend_Score'].diff(periods=4)
    
    # =========================================================
    # BULLETPROOF MERGE: Preserve Future Dates (Outer Join)
    # For plotting, join the raw daily prices with AI scores
    cols_to_keep = ['Best_Score', 'Blend_Score', 'Velocity', 'AI_Volatility_Score', 'Crash_Index', 'V_1980', 'V_2000', '1980_Yield_Raw', '2000_Yield_Raw']
    if f'{asset}_M1980_F12' in df.columns: cols_to_keep.append(f'{asset}_M1980_F12')
    if f'{asset}_M1980_F24' in df.columns: cols_to_keep.append(f'{asset}_M1980_F24')
    if f'{asset}_M1980_F6' in df.columns: cols_to_keep.append(f'{asset}_M1980_F6')
    if f'{asset}_M2000_F12' in df.columns: cols_to_keep.append(f'{asset}_M2000_F12')
    ai_data = df[cols_to_keep].copy()
    combined = raw.join(ai_data, how='outer')
    
    combined['Best_Score'] = combined['Best_Score'].ffill().bfill()
    combined['Blend_Score'] = combined['Blend_Score'].ffill().bfill()
    combined['Velocity'] = combined['Velocity'].ffill().bfill().fillna(0)
    combined['AI_Volatility_Score'] = combined['AI_Volatility_Score'].ffill().bfill()
    combined['Crash_Index'] = combined['Crash_Index'].ffill().bfill().fillna(0)
    combined['V_1980'] = combined['V_1980'].ffill().bfill().fillna(0)
    combined['V_2000'] = combined['V_2000'].ffill().bfill().fillna(0)
    combined['1980_Yield_Raw'] = combined['1980_Yield_Raw'].ffill().bfill().fillna(0)
    
    for c in [f'{asset}_M1980_F12', f'{asset}_M1980_F24', f'{asset}_M1980_F6', f'{asset}_M2000_F12']:
        if c in combined.columns:
            combined[c] = combined[c].ffill().bfill().fillna(0)
            
    combined['2000_Yield_Raw'] = combined['2000_Yield_Raw'].ffill().bfill().fillna(0)
    
    # =========================================================
    # TRADING SIGNAL & BACKTEST
    # =========================================================
    # Initial Signal: Long (1) if Score >= 75, Neutral (0) if 45 <= Score < 75, Short (-1) if Score < 45
    combined['Signal'] = np.where(combined['Blend_Score'] >= 75, 1, 
                         np.where(combined['Blend_Score'] < 45, -1, 0))
                         
    # DEEP THINK HEURISTIC OVERRIDE
    # 1. Crash Avoidance (RED LIGHT): Crash Index spikes > 15
    crash_mask = combined['Crash_Index'] >= 15
    combined['Signal'] = np.where(crash_mask, -1, combined['Signal'])
    
    # 2. Safe Uptrend (GREEN LIGHT): 2000 YC positive AND Crash Index quiet (-5 to 5)
    uptrend_mask = (combined['2000_Yield_Raw'] > 0) & (combined['Crash_Index'] >= -5) & (combined['Crash_Index'] <= 5)
    combined['Signal'] = np.where(uptrend_mask & (~crash_mask), 1, combined['Signal'])
    
    # Shift signal by 1 day to avoid lookahead bias (trade on next day's close)
    combined['Position'] = combined['Signal'].shift(1).fillna(0)
    combined['Close'] = combined['Close'].interpolate(method='linear')
    combined['Daily_Return'] = combined['Close'].pct_change().fillna(0)
    combined['Strategy_Return'] = (combined['Position'] * combined['Daily_Return']).fillna(0)
    
    # Cumulative Returns (start at 100)
    # Critical fix: fillna(0) ensures no NaNs corrupt the cumprod
    combined['Cum_Market'] = (1 + combined['Daily_Return']).cumprod() * 100
    combined['Cum_Strategy'] = (1 + combined['Strategy_Return']).cumprod() * 100

    # Signal Masks for Plotting Backgrounds
    long_mask = combined['Signal'] == 1
    neutral_mask = combined['Signal'] == 0
    short_mask = combined['Signal'] == -1
    
    # =========================================================
    # Plotting (Daily PDF using 'combined' to show the Future)
    # =========================================================
    pdf = combined.loc[combined.index >= args.start].copy()
    if args.end:
        pdf = pdf.loc[pdf.index <= args.end].copy()
        
    if pdf.empty:
        print(f"Error: Plotting data is empty for range.")
        sys.exit(1)
        
    pdf['Close'] = pdf['Close'].interpolate(method='linear')
    plt.style.use('default')
    # Change to 4 subplots, remove backtest panel
    fig, axes = plt.subplots(4, 1, figsize=(16, 20), sharex=True, gridspec_kw={'height_ratios': [2.5, 1, 1.2, 1.2]})
    fig.patch.set_facecolor('white')
    
    # Force axes to be white with black text to prevent any dark mode bleed
    for ax in axes:
        ax.set_facecolor('white')
        ax.tick_params(colors='black', labelcolor='black')
        for spine in ax.spines.values():
            spine.set_color('black')
    ax1, ax2, ax3, ax4 = axes
    
    # AX1
    ax1.plot(pdf.index, pdf['Close'], color='black', lw=1.5, label=f'{asset} Daily Price')
    ax1.plot(pdf.index, pdf['MA40'], color='orange', lw=1.5, linestyle='--', label='Daily MA40 Filter')
    ax1.set_ylabel('Asset Price', color='black', fontsize=12)
    
    ax1_twin = ax1.twinx()
    ax1_twin.plot(pdf.index, pdf['Best_Score'], color='blue', lw=1.5, linestyle='--', alpha=0.7, label=f'Best 1st ({best_model["name"]})')
    ax1_twin.plot(pdf.index, pdf['Blend_Score'], color='green', lw=3.0, alpha=0.9, label=f'RF Blend [{", ".join(blend_info)}]')
    ax1_twin.axhline(80, color='red', linestyle=':', alpha=0.5)
    ax1_twin.set_ylabel('Directional Score', color='black')
    ax1_twin.set_ylim(-5, 105)
    
    date_str = f"({args.start} ~ {args.end})" if args.end else f"(from {args.start})"
    ax1.set_title(f'{asset} Daily Master {date_str} | Best AUC: {best_model["auc"]:.4f} vs RF AUC: {rf_auc:.4f}', fontsize=14, fontweight='bold')
    
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax1_twin.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc='upper left')
    ax1.grid(True, alpha=0.2)
    
    # AX2 (Velocity Daily Forward Filled)
    ax2.fill_between(pdf.index, 0, pdf['Velocity'], where=(pdf['Velocity'] >= 0), color='green', alpha=0.5, interpolate=True)
    ax2.fill_between(pdf.index, 0, pdf['Velocity'], where=(pdf['Velocity'] < 0), color='red', alpha=0.5, interpolate=True)
    ax2.axhline(0, color='black', lw=1)
    ax2.set_title('Directional Momentum Acceleration (Daily Area)', fontsize=12, fontweight='bold', color='black')
    ax2.grid(True, alpha=0.2)
    
    # AX3
    ax3.plot(pdf.index, pdf['AI_Volatility_Score'], color='purple', lw=2.5, label='AI Volatility Score')
    ax3.set_title('AI Volatility Engine (Risk Pre-Warning)', fontsize=12, fontweight='bold', color='black')
    ax3.legend(loc='upper left')
    ax3.grid(True, alpha=0.2)
    
    # =========================================================================
    # Panel 4: Deep Think Logic V7.0 (The Sniper: Dual Sensor & MA Defense)
    # =========================================================================
    f6_col = f'{asset}_M1980_F6'
    f12_col = f'{asset}_M2000_F12'
    
    # 1. Dual Sensor Shock (Level < 80 AND 20-day Velocity <= -15)
    if f6_col in pdf.columns:
        cond_crash_1980 = (pdf[f6_col].fillna(0) < 80) & (pdf[f6_col].fillna(0).diff(20) <= -15)
        ax4.plot(pdf.index, pdf[f6_col], color='purple', lw=1.5, label='M1980_F6 (Inflation Shock Sensor)')
    else:
        cond_crash_1980 = pd.Series(False, index=pdf.index)
        
    if f12_col in pdf.columns:
        cond_crash_2000 = (pdf[f12_col].fillna(0) < 80) & (pdf[f12_col].fillna(0).diff(20) <= -15)
        ax4.plot(pdf.index, pdf[f12_col], color='dodgerblue', lw=1.5, label='M2000_F12 (Valuation Shock Sensor)')
    else:
        cond_crash_2000 = pd.Series(False, index=pdf.index)
        
    macro_panic = cond_crash_1980 | cond_crash_2000
    
    # 2. Moving Average Defenses
    ma40 = pdf['Close'].rolling(window=40).mean()
    ma200 = pdf['Close'].rolling(window=200).mean()
    
    bull_rebound = (pdf['Close'] > ma40)
    trend_collapse = (pdf['Close'] < ma200)
    
    # 3. Final State Machine (The Sniper)
    pdf['V7_Red_Beam'] = np.nan
    pdf.loc[macro_panic | trend_collapse, 'V7_Red_Beam'] = 1
    pdf.loc[bull_rebound, 'V7_Red_Beam'] = 0
    pdf['V7_Red_Beam'] = pdf['V7_Red_Beam'].ffill().fillna(0)
    
    pdf['Red_Beam'] = (pdf['V7_Red_Beam'] == 1)
    pdf['Yellow_Beam'] = pd.Series(False, index=pdf.index) # V7 eliminates the yellow beam concept
    
    ax4.axhline(80, color='red', linestyle='--', lw=1.5, label='Danger Zone (< 80)')
    ax4.fill_between(pdf.index, 0, 100, where=pdf['Red_Beam'], color='red', alpha=0.4, label='V7 RED BEAM (Crash / Trend Collapse)')
    
    ax4.set_title('Deep Think Logic V7.0 (The Sniper: Dual Sensor & MA Defense)', fontsize=12, fontweight='bold', color='crimson')
    ax4.set_ylabel('Macro Sensor Score', color='black')
    ax4.legend(loc='lower left')
    ax4.grid(True, alpha=0.2)
    ax4.set_ylim(-5, 105)
    
    for ax in [ax1, ax2, ax3, ax4]:
        ax.fill_between(pdf.index, 0, 1, where=short_mask[pdf.index], color='red', alpha=0.05, transform=ax.get_xaxis_transform())
        ax.fill_between(pdf.index, 0, 1, where=long_mask[pdf.index], color='lime', alpha=0.05, transform=ax.get_xaxis_transform())
        
    for ax in [ax1, ax2, ax3]:
        ax.fill_between(pdf.index, 0, 1, where=pdf['Red_Beam'], color='red', alpha=0.2, transform=ax.get_xaxis_transform())
    
    last_actual_date = pdf['Close'].dropna().index[-1]
    if last_actual_date >= pd.to_datetime(args.start):
        if args.end is None or last_actual_date <= pd.to_datetime(args.end):
            for ax in [ax1, ax2, ax3, ax4]:
                ax.axvline(last_actual_date, color='black', linestyle='--', alpha=0.6)
                
    plt.tight_layout()
    date_suffix = f"{args.start}_to_{args.end}" if args.end else f"from_{args.start}"
    out_path_base = f'output/{asset}_Daily_Dual_Master_{date_suffix}'
    
    # Save Image
    plt.savefig(out_path_base + '.png', dpi=200)
    print(f"\n[*] Dashboard chart saved to: {out_path_base}.png")
    
    # Save CSV Data for Deep Research
    csv_cols = ['Close', 'MA40', 'Best_Score', 'Blend_Score', 'Velocity', 'AI_Volatility_Score', 'Real_Vol']
    pdf_export = pdf[[col for col in csv_cols if col in pdf.columns]]
    pdf_export.to_csv(out_path_base + '.csv')
    print(f"[*] Dashboard DATA saved to CSV: {out_path_base}.csv")
    
    print("==================================================================")

if __name__ == '__main__':
    main()
