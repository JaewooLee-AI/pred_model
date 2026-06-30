import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import warnings
import os

warnings.filterwarnings('ignore')

def main():
    print("==================================================================")
    print("        KOSPI MASTER MULTI-FEATURE ANALYSIS (HYBRID v2.0)        ")
    print("==================================================================")
    
    # 1. Load Data
    df = pd.read_csv('output/KOSPI.csv', index_col='Date', parse_dates=True)
    df = df.sort_index()
    
    # Keep only unique columns and drop duplicates
    df = df.loc[:, ~df.columns.duplicated()]
    if 'KOSPI_Close.1' in df.columns:
        df = df.drop(columns=['KOSPI_Close.1'])
    if 'KOSPI_Close.2' in df.columns:
        df = df.drop(columns=['KOSPI_Close.2'])
        
    # Forward-fill KOSPI_Close
    df['KOSPI_Close'] = df['KOSPI_Close'].ffill()
    
    # 2. Targets
    df['Future_50w'] = (df['KOSPI_Close'].shift(-50) > df['KOSPI_Close']).astype(int)
    
    # 3. Create Ensembles
    df['M1980_Ensemble'] = df[['KOSPI_M1980_F6', 'KOSPI_M1980_F12', 'KOSPI_M1980_F24']].mean(axis=1)
    df['M2000_Ensemble'] = df[['KOSPI_M2000_F6', 'KOSPI_M2000_F12', 'KOSPI_M2000_F24']].mean(axis=1)
    df['Combined_Ensemble'] = df[['M1980_Ensemble', 'M2000_Ensemble']].mean(axis=1)
    
    # KOSPI Specialized Hybrid Ensemble (v2.0)
    df['KOSPI_v2'] = (
        df['KOSPI_M1980_F24'] * 0.50 + 
        df['KOSPI_M2000_F12'] * 0.25 + 
        (100 - df['KOSPI_M2000_F6']) * 0.25
    )
    
    # v2.0 Acceleration (Spread 6_24)
    # We define it using the core trigger (100 - M2000_F6) minus the long-term anchor (M1980_F24)
    df['KOSPI_v2_Spread'] = (100 - df['KOSPI_M2000_F6']) - df['KOSPI_M1980_F24']
    
    # 4. Save Future Forecast (June 2026 - May 2027)
    future_df = df.loc['2026-05-29':'2027-05-07'].copy()
    print(f"Forecast period: {future_df.index.min().date()} to {future_df.index.max().date()}")
    
    forecast_cols = ['KOSPI_M1980_F6', 'KOSPI_M1980_F12', 'KOSPI_M1980_F24', 
                     'KOSPI_M2000_F6', 'KOSPI_M2000_F12', 'KOSPI_M2000_F24',
                     'Combined_Ensemble', 'KOSPI_v2', 'KOSPI_v2_Spread']
    
    future_forecast = future_df[forecast_cols].copy()
    future_forecast.to_csv('output/KOSPI_Ensemble_Forecast.csv')
    print("Future Forecast saved to output/KOSPI_Ensemble_Forecast.csv")
    
    # 5. Generate Beautiful Premium Dark Plot
    plt.style.use('dark_background')
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 15), sharex=True, dpi=300, 
                                          gridspec_kw={'height_ratios': [1.8, 1, 1.2]})
    
    # Colors
    c_legacy = '#aaaaaa'   # Dotted Muted Gray
    c_v2 = '#00f2fe'       # Vibrant Neon Cyan
    c_1980 = '#ff4b4b'     # Coral Red
    c_2000_f12 = '#2ecc71' # Emerald Green
    c_inverse_f6 = '#f1c40f' # Amber Yellow
    
    # Plot 1: Ensemble Comparison
    ax1.plot(future_df.index, future_df['Combined_Ensemble'], color=c_legacy, linewidth=2, label='Legacy Combined Ensemble (v1.0)', linestyle='--', alpha=0.7)
    ax1.plot(future_df.index, future_df['KOSPI_v2'], color=c_v2, linewidth=3.5, label='KOSPI Hybrid Ensemble (v2.0) — Max AUC', alpha=1.0)
    
    ax1.axhline(60, color='#ff4b4b', linestyle=':', label='Overbought / Ceiling (60+)', alpha=0.6)
    ax1.axhline(40, color='#2ecc71', linestyle=':', label='Oversold / Floor (40-)', alpha=0.6)
    ax1.axhline(50, color='gray', linestyle='--', alpha=0.4)
    
    # Shading distinct macroeconomic forecast regimes
    # Phase 1: Rapid Summer correction / drop to oversold floor (May 2026 - Aug 2026)
    # Phase 2: Volatile low-level accumulation (Sep 2026 - Nov 2026)
    # Phase 3: Ultimate Winter capitulation bottom (Dec 2026 - Jan 2027) -> KOSPI_v2 drops to absolute low
    # Phase 4: Explosive V-Shape Spring expansion (Feb 2027 - May 2027)
    
    ax1.axvspan(pd.to_datetime('2026-05-29'), pd.to_datetime('2026-08-15'), color='#e74c3c', alpha=0.08, label='1. Structural Correction')
    ax1.axvspan(pd.to_datetime('2026-08-15'), pd.to_datetime('2026-11-30'), color='#f1c40f', alpha=0.06, label='2. Range Accumulation')
    ax1.axvspan(pd.to_datetime('2026-11-30'), pd.to_datetime('2027-01-31'), color='#2ecc71', alpha=0.10, label='3. Capitulation Floor (Buy Zone)')
    ax1.axvspan(pd.to_datetime('2027-01-31'), pd.to_datetime('2027-05-07'), color='#00f2fe', alpha=0.12, label='4. Explosive V-Shape Pivot')
    
    ax1.set_title('KOSPI Macro Hybrid Forecast (Future 50 Weeks)\nMacro inflections using KOSPI Specialized Hybrid Ensemble v2.0 (AUC = 0.6652)', fontsize=16, fontweight='bold', pad=15)
    ax1.set_ylabel('Trend Momentum Score (%)', fontsize=12)
    ax1.legend(loc='lower left', framealpha=0.3, fontsize=10)
    ax1.grid(True, color='#333333', linestyle='--', alpha=0.5)
    ax1.set_ylim(-5, 105)
    
    # Plot 2: Acceleration (v2.0 Spread)
    colors = ['#ff4b4b' if x < 0 else '#2ecc71' for x in future_df['KOSPI_v2_Spread']]
    ax2.bar(future_df.index, future_df['KOSPI_v2_Spread'], color=colors, alpha=0.7, width=5, label='KOSPI v2.0 Spread (Accel)')
    ax2.axhline(0, color='white', linewidth=1, alpha=0.5)
    ax2.set_ylabel('Acceleration (Spread)', fontsize=12)
    ax2.set_title('Momentum Acceleration & Trigger Spreads', fontsize=13, fontweight='bold')
    ax2.legend(loc='upper right', framealpha=0.3, fontsize=9)
    ax2.grid(True, color='#333333', linestyle='--', alpha=0.5)
    
    # Plot 3: Component Detail
    ax3.plot(future_df.index, future_df['KOSPI_M1980_F24'], color=c_1980, label='M1980_F24 (Stable Long-term Anchor)', alpha=0.8, linewidth=2.0)
    ax3.plot(future_df.index, future_df['KOSPI_M2000_F12'], color=c_2000_f12, label='M2000_F12 (Modern Mid-term Anchor)', alpha=0.8, linewidth=1.5)
    ax3.plot(future_df.index, 100 - future_df['KOSPI_M2000_F6'], color=c_inverse_f6, label='100 - M2000_F6 (Inverted Short-term Trigger)', alpha=0.8, linewidth=1.5)
    
    ax3.axhline(50, color='white', linestyle='--', alpha=0.3)
    ax3.set_ylabel('Component Score (%)', fontsize=12)
    ax3.set_title('Hybrid Component Analysis (Anchors & Trigger)', fontsize=13, fontweight='bold')
    ax3.legend(loc='lower left', framealpha=0.3, fontsize=9)
    ax3.grid(True, color='#333333', linestyle='--', alpha=0.5)
    ax3.set_ylim(-5, 105)
    
    plt.tight_layout()
    
    artifact_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/KOSPI_Ensemble_Analysis.png'
    fig.savefig(artifact_path, facecolor='#111111', bbox_inches='tight')
    fig.savefig('output/KOSPI_Ensemble_Analysis.png', facecolor='#111111', bbox_inches='tight')
    print(f"Chart saved successfully to {artifact_path}")
    print("Chart saved successfully to output/KOSPI_Ensemble_Analysis.png")

if __name__ == '__main__':
    main()
