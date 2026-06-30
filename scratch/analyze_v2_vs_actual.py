import pandas as pd
import numpy as np

def diagnose_2025():
    df = pd.read_csv('V2/models/SP500.csv', index_col=0, parse_dates=True)
    
    # 2025년 2월 ~ 6월(관세 하락장 포함) 필터링
    start = '2025-02-01'
    end = '2025-06-30'
    mask = (df.index >= start) & (df.index <= end)
    df_2025 = df[mask].copy()
    
    print("=== 2025 SPRING DIAGNOSTIC (ACTUAL VS SCORE) ===")
    
    for idx, row in df_2025.iterrows():
        date_str = idx.strftime('%Y-%m-%d')
        actual_price = row['SP500_Close']
        actual_vol = row['SP500_VOL_12_Close']
        
        # 스코어
        score_f12 = row['SP500_M1980_Close_F12']
        score_f24 = row['SP500_M1980_Close_F24']
        score_vol = row['SP500_M1980_VOL_12_Close_F24']
        
        print(f"Date: {date_str} | Actual Price: {actual_price:.1f} | Actual VOL: {actual_vol:.1f} | F12_Score: {score_f12:.1f} | F24_Score: {score_f24:.1f} | VOL_Score: {score_vol:.1f}")

    print("\n=== SCORE STATISTICS OVER ENTIRE 2025 ===")
    mask_full_year = (df.index >= '2025-01-01') & (df.index <= '2025-12-31')
    df_full = df[mask_full_year]
    print("F12_Score Mean:", df_full['SP500_M1980_Close_F12'].mean())
    print("F12_Score Min:", df_full['SP500_M1980_Close_F12'].min())
    print("F12_Score Max:", df_full['SP500_M1980_Close_F12'].max())
    
    # Check class imbalance in target
    print("\n=== 50-WEEK TARGET CLASS IMBALANCE ===")
    df['Target_Up'] = (df['SP500_Close'] > df['SP500_Close'].shift(50)).astype(int)
    print("Total UP counts:", df['Target_Up'].sum())
    print("Total DOWN counts:", len(df) - df['Target_Up'].sum())

if __name__ == '__main__':
    diagnose_2025()
