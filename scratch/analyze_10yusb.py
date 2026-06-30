import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

def analyze_bonds():
    print("Loading 10YUSB data...")
    df = pd.read_csv('output/10YUSB.csv', index_col='Date', parse_dates=True)
    df = df.sort_index()
    
    # Fill NaNs in Close (Yield)
    df['10YUSB_Close'] = df['10YUSB_Close'].ffill()
    
    # Feature Engineering (M1980)
    df['M1980_Spread_6_24'] = df['10YUSB_M1980_F6'] - df['10YUSB_M1980_F24']
    df['M1980_Ensemble'] = (df['10YUSB_M1980_F24'] / 100.0)
    df['M1980_Hybrid'] = (df['M1980_Spread_6_24'] / 100.0) + df['M1980_Ensemble']
    
    # Feature Engineering (M2000)
    df['M2000_Spread_6_24'] = df['10YUSB_M2000_F6'] - df['10YUSB_M2000_F24']
    df['M2000_Ensemble'] = (df['10YUSB_M2000_F24'] / 100.0)
    df['M2000_Hybrid'] = (df['M2000_Spread_6_24'] / 100.0) + df['M2000_Ensemble']
    
    # Horizons
    horizons = [12, 24, 50]
    
    for h in horizons:
        # Target: Yield is HIGHER after h weeks?
        df[f'Target_{h}w'] = (df['10YUSB_Close'].shift(-h) > df['10YUSB_Close']).astype(int)
        
    eval_df = df.dropna(subset=['10YUSB_Close', 'M1980_Spread_6_24', 'M2000_Spread_6_24'])
    
    print("\n=== ROC-AUC 분석: 10년물 국채 금리 (Yield) 방향성 예측 ===")
    
    for h in horizons:
        target = eval_df[f'Target_{h}w']
        valid_idx = eval_df['10YUSB_Close'].shift(-h).notna()
        
        if valid_idx.sum() > 0:
            y_true = target[valid_idx]
            
            roc_1980_f24 = roc_auc_score(y_true, eval_df.loc[valid_idx, '10YUSB_M1980_F24'])
            roc_1980_hybrid = roc_auc_score(y_true, eval_df.loc[valid_idx, 'M1980_Hybrid'])
            
            roc_2000_f24 = roc_auc_score(y_true, eval_df.loc[valid_idx, '10YUSB_M2000_F24'])
            roc_2000_hybrid = roc_auc_score(y_true, eval_df.loc[valid_idx, 'M2000_Hybrid'])
            
            print(f"Horizon {h}w:")
            print(f"  [M1980] F24: {roc_1980_f24:.4f} | Hybrid(v1.0): {roc_1980_hybrid:.4f}")
            print(f"  [M2000] F24: {roc_2000_f24:.4f} | Hybrid(v1.0): {roc_2000_hybrid:.4f}")
            if roc_2000_hybrid > roc_1980_hybrid:
                print(f"  => M2000 승리! (+{roc_2000_hybrid - roc_1980_hybrid:.4f})")
            else:
                print(f"  => M1980 승리! (+{roc_1980_hybrid - roc_2000_hybrid:.4f})")
            print("-" * 40)
            
    # 시각화 (M2000_Hybrid vs Yield)
    plot_df = eval_df.loc['2015':]
    
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), gridspec_kw={'height_ratios': [2, 1]})
    
    ax1.plot(plot_df.index, plot_df['10YUSB_Close'], color='#ff9999', label='10Y US Treasury Yield (%)', linewidth=2)
    ax1.set_title('10-Year US Treasury Yield vs v1.0 Macro Momentum (M2000)', fontsize=16)
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.2)
    
    ax2.plot(plot_df.index, plot_df['M2000_Hybrid'], color='cyan', label='M2000 Hybrid Momentum (v1.0)', linewidth=2)
    ax2.axhline(0, color='gray', linestyle='--')
    ax2.legend(loc='upper left')
    ax2.grid(True, alpha=0.2)
    
    plt.tight_layout()
    plt.savefig('/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/10YUSB_Analysis.png')
    print("\n차트가 10YUSB_Analysis.png로 저장되었습니다.")

if __name__ == "__main__":
    analyze_bonds()
