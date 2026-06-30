import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

def main():
    df = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)
    df = df.sort_index()
    
    # 1. Feature Engineering
    df['Spread_6_24'] = df['SP500_M1980_F6'] - df['SP500_M1980_F24']
    
    # 미분값 (Velocity) - 4주간의 Spread 변화량
    df['Velocity_4w'] = df['Spread_6_24'] - df['Spread_6_24'].shift(4)
    df['Velocity_12w'] = df['Spread_6_24'] - df['Spread_6_24'].shift(12)
    
    # V1.0 기본 모델: M1980
    df['Ensemble_Avg'] = df['SP500_M1980_F24']
    
    # V1.0 확장: Spread와 Velocity를 정규화하여 하나로 섞어보기 (Z-score)
    spread_z = (df['Spread_6_24'] - df['Spread_6_24'].mean()) / df['Spread_6_24'].std()
    vel_z = (df['Velocity_4w'] - df['Velocity_4w'].mean()) / df['Velocity_4w'].std()
    
    df['v1_0_Plus_Velocity'] = spread_z + vel_z
    
    # 2. Target Creation (Horizon: 12w, 24w, 50w)
    horizons = [12, 24, 50]
    for h in horizons:
        df[f'Target_{h}w'] = (df['SP500_Close'].shift(-h) > df['SP500_Close']).astype(int)
        
    eval_df = df.dropna(subset=['SP500_Close', 'Spread_6_24', 'Velocity_4w', 'Velocity_12w'])
    
    print("=== ROC-AUC 분석 (미분값의 예측력) ===")
    for h in horizons:
        target = eval_df[f'Target_{h}w']
        valid_idx = eval_df['SP500_Close'].shift(-h).notna()
        
        if valid_idx.sum() > 0:
            roc_spread = roc_auc_score(target[valid_idx], eval_df.loc[valid_idx, 'Spread_6_24'])
            roc_vel4 = roc_auc_score(target[valid_idx], eval_df.loc[valid_idx, 'Velocity_4w'])
            roc_vel12 = roc_auc_score(target[valid_idx], eval_df.loc[valid_idx, 'Velocity_12w'])
            roc_combined = roc_auc_score(target[valid_idx], eval_df.loc[valid_idx, 'v1_0_Plus_Velocity'])
            
            print(f"Horizon {h}w:")
            print(f"  - 기존 Spread_6_24: {roc_spread:.4f}")
            print(f"  - 미분값(Velocity_4w): {roc_vel4:.4f}")
            print(f"  - 미분값(Velocity_12w): {roc_vel12:.4f}")
            print(f"  - 하이브리드(Spread + Vel4w): {roc_combined:.4f}\n")
            
    # 시각화: SP500 주가와 Velocity의 관계 (최근 5년)
    plot_df = eval_df.loc['2018':]
    
    plt.style.use('dark_background')
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 12), gridspec_kw={'height_ratios': [2, 1, 1]})
    
    ax1.plot(plot_df.index, plot_df['SP500_Close'], color='white', label='S&P 500')
    ax1.set_title('S&P 500 Price vs Spread vs Velocity', fontsize=16)
    ax1.legend(loc='upper left')
    
    ax2.plot(plot_df.index, plot_df['Spread_6_24'], color='cyan', label='Spread_6_24 (Momentum)')
    ax2.axhline(0, color='gray', linestyle='--')
    ax2.legend(loc='upper left')
    
    # Velocity를 색상으로 강조 (양수: 초록, 음수: 빨강)
    colors = ['#ff9999' if x < 0 else '#99ff99' for x in plot_df['Velocity_4w']]
    ax3.bar(plot_df.index, plot_df['Velocity_4w'], color=colors, width=5, label='Velocity 4w (Derivative)')
    ax3.axhline(0, color='gray', linestyle='--')
    ax3.legend(loc='upper left')
    
    plt.tight_layout()
    plt.savefig('/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/Velocity_Analysis.png')
    print("차트가 Velocity_Analysis.png로 저장되었습니다.")

if __name__ == "__main__":
    main()
