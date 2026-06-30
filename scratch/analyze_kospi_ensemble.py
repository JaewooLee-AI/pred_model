import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def main():
    print("Loading existing KOSPI F12/F24 datasets...")
    m1980 = pd.read_csv('docs/KOSPI_M1980.csv', index_col='Date', parse_dates=True)
    m2000 = pd.read_csv('docs/KOSPI_M2000.csv', index_col='Date', parse_dates=True)
    
    # Clean up M2000 to drop target if present to prevent overlap
    m2000 = m2000.drop(columns=['KOSPI_Close'], errors='ignore')
    
    # Merge
    df = m1980.join(m2000, how='outer').sort_index()
    df['KOSPI_Close'] = df['KOSPI_Close'].ffill()
    df = df.dropna(subset=['KOSPI_Close'])
    
    # Calculate Base Ensemble Score (F12 + F24 only, since F6 is pending/optional)
    # Weights: F12=60%, F24=40%
    df['M1980_Score'] = (df['KOSPI_M1980_F12'] * 0.6 + df['KOSPI_M1980_F24'] * 0.4)
    df['M2000_Score'] = (df['KOSPI_M2000_F12'] * 0.6 + df['KOSPI_M2000_F24'] * 0.4)
    
    df['Ensemble_Score'] = df[['M1980_Score', 'M2000_Score']].mean(axis=1)
    
    # Momentum Acceleration
    df['Ensemble_MA4'] = df['Ensemble_Score'].rolling(window=4).mean()
    df['Acceleration'] = df['Ensemble_MA4'].diff(4)
    
    # Recent data (last 2.5 years)
    df_recent = df.loc['2022-01-01':].copy()
    
    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    
    axes[0].plot(df_recent.index, df_recent['KOSPI_Close'], color='black', linewidth=2)
    axes[0].set_title('KOSPI Composite Index', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Index')
    axes[0].grid(True, alpha=0.3)
    
    axes[1].plot(df_recent.index, df_recent['Ensemble_Score'], color='blue', linewidth=2, label='Ensemble Score (F12+F24)')
    axes[1].axhline(y=50, color='gray', linestyle='--', alpha=0.5)
    axes[1].axhline(y=60, color='red', linestyle='--', alpha=0.5, label='Bullish (60)')
    axes[1].axhline(y=40, color='green', linestyle='--', alpha=0.5, label='Bearish (40)')
    axes[1].set_title('Macro Ensemble Score (F12+F24)', fontsize=12, fontweight='bold')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    axes[2].bar(df_recent.index, df_recent['Acceleration'], color=np.where(df_recent['Acceleration']>0, 'red', 'blue'), alpha=0.6, width=5)
    axes[2].set_title('Momentum Acceleration (4-Week Change)', fontsize=12, fontweight='bold')
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('output/KOSPI_Ensemble_Analysis.png', dpi=300)
    print("Analysis saved to output/KOSPI_Ensemble_Analysis.png")

if __name__ == '__main__':
    main()
