import pandas as pd

def diagnose_full_2025():
    df = pd.read_csv('V2/models/SP500.csv', index_col=0, parse_dates=True)
    
    # 2025년 1월 ~ 12월 전체 필터링
    start = '2025-01-01'
    end = '2025-12-31'
    mask = (df.index >= start) & (df.index <= end)
    df_2025 = df[mask].copy()
    
    print("=== FULL 2025 DIAGNOSTIC (ACTUAL VS SCORE) ===")
    
    for idx, row in df_2025.iterrows():
        date_str = idx.strftime('%Y-%m-%d')
        actual_price = row['SP500_Close']
        score_f12 = row['SP500_M1980_Close_F12']
        score_f24 = row['SP500_M1980_Close_F24']
        
        print(f"Date: {date_str} | Actual Price: {actual_price:.1f} | M1980_F12: {score_f12:.1f} | M1980_F24: {score_f24:.1f}")

if __name__ == '__main__':
    diagnose_full_2025()
