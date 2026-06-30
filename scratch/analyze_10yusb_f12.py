import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

def analyze_bonds_f12():
    print("Loading 10YUSB data...")
    df = pd.read_csv('output/10YUSB.csv', index_col='Date', parse_dates=True)
    df = df.sort_index()
    
    # Fill NaNs in Close (Yield)
    df['10YUSB_Close'] = df['10YUSB_Close'].ffill()
    
    # We focus on M2000 as established previously
    f6 = df['10YUSB_M2000_F6'] / 100.0
    f12 = df['10YUSB_M2000_F12'] / 100.0
    f24 = df['10YUSB_M2000_F24'] / 100.0
    
    # Combinations involving F12
    # 1. Pure F12
    df['Pure_F12'] = f12
    
    # 2. Spread(12-24) + Anchor(24) -> F12 as fast line
    df['Spread_12_24'] = f12 - f24
    df['Hybrid_12_24'] = df['Spread_12_24'] + f24
    
    # 3. Spread(6-12) + Anchor(12) -> F12 as slow anchor
    df['Spread_6_12'] = f6 - f12
    df['Hybrid_6_12'] = df['Spread_6_12'] + f12
    
    # 4. Old v1.0 reference for comparison
    df['Spread_6_24'] = f6 - f24
    df['Hybrid_6_24'] = df['Spread_6_24'] + f24
    
    horizons = [12, 24, 50]
    
    for h in horizons:
        df[f'Target_{h}w'] = (df['10YUSB_Close'].shift(-h) > df['10YUSB_Close']).astype(int)
        
    eval_df = df.dropna(subset=['10YUSB_Close', 'Pure_F12', 'Spread_12_24', 'Spread_6_12', 'Spread_6_24'])
    
    print("\n=== ROC-AUC 분석: M2000 10YUSB에서 F12 활용 ===")
    
    for h in horizons:
        target = eval_df[f'Target_{h}w']
        valid_idx = eval_df['10YUSB_Close'].shift(-h).notna()
        
        if valid_idx.sum() > 0:
            y_true = target[valid_idx]
            
            roc_ref = roc_auc_score(y_true, eval_df.loc[valid_idx, 'Hybrid_6_24'])
            roc_f12 = roc_auc_score(y_true, eval_df.loc[valid_idx, 'Pure_F12'])
            roc_h12_24 = roc_auc_score(y_true, eval_df.loc[valid_idx, 'Hybrid_12_24'])
            roc_h6_12 = roc_auc_score(y_true, eval_df.loc[valid_idx, 'Hybrid_6_12'])
            
            print(f"Horizon {h}w:")
            print(f"  [기존 v1.0] Hybrid(F6, F24):    {roc_ref:.4f}")
            print(f"  [F12 단일]  Pure F12:           {roc_f12:.4f}")
            print(f"  [F12 빠른선] Hybrid(F12, F24): {roc_h12_24:.4f}")
            print(f"  [F12 느린선] Hybrid(F6, F12):  {roc_h6_12:.4f}")
            
            best_roc = max(roc_ref, roc_f12, roc_h12_24, roc_h6_12)
            if best_roc == roc_ref: winner = "기존 v1.0"
            elif best_roc == roc_f12: winner = "Pure F12"
            elif best_roc == roc_h12_24: winner = "Hybrid(F12, F24)"
            else: winner = "Hybrid(F6, F12)"
            
            print(f"  => {h}w 승자: {winner} ({best_roc:.4f})")
            print("-" * 50)
            
    # 시각화 (Best F12 combo vs Yield)
    plot_df = eval_df.loc['2015':]
    
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [2, 1]})
    
    ax1.plot(plot_df.index, plot_df['10YUSB_Close'], color='#ff9999', label='10Y US Treasury Yield (%)', linewidth=2)
    ax1.set_title('10-Year US Treasury Yield vs F12 Hybrid (M2000)', fontsize=16)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.2)
    
    # We'll plot Hybrid(12, 24) since F12 as fast line is a common interpretation
    ax2.plot(plot_df.index, plot_df['Hybrid_12_24'], color='orange', label='Hybrid_12_24 (Spread_12_24 + F24)', linewidth=2)
    ax2.plot(plot_df.index, plot_df['Hybrid_6_24'], color='cyan', alpha=0.5, label='Hybrid_6_24 (Old v1.0)', linewidth=1)
    ax2.axhline(0, color='gray', linestyle='--')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.savefig('/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/10YUSB_F12_Analysis.png')
    print("\n차트가 10YUSB_F12_Analysis.png로 저장되었습니다.")

if __name__ == "__main__":
    analyze_bonds_f12()
