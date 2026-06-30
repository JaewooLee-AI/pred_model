import pandas as pd

def analyze_2025_volatility():
    # Load the V2 XGBoost Master Data
    df = pd.read_csv('V2/models/SP500.csv', index_col=0, parse_dates=True)
    
    # Filter 2025
    start = '2025-01-01'
    end = '2025-12-31'
    mask = (df.index >= start) & (df.index <= end)
    df_2025 = df[mask].copy()
    
    print("=========================================================================================")
    print(" 🌪️ 2025 VOLATILITY (FEAR) DIAGNOSTIC: ACTUAL vs V2 XGBOOST PREDICTION")
    print("=========================================================================================")
    print(f"{'Date':<12} | {'Actual_Close':<12} | {'Actual_VOL':<10} | {'VOL_F6':<8} | {'VOL_F12':<8} | {'VOL_F24':<8}")
    print("-" * 89)
    
    for idx, row in df_2025.iterrows():
        date_str = idx.strftime('%Y-%m-%d')
        
        # Actuals
        actual_price = row['SP500_Close']
        actual_vol = row['SP500_VOL_12_Close']
        
        # VOL XGBoost Scores (M1980 Base)
        vol_f6 = row['SP500_M1980_VOL_12_Close_F6']
        vol_f12 = row['SP500_M1980_VOL_12_Close_F12']
        vol_f24 = row['SP500_M1980_VOL_12_Close_F24']
        
        # Highlight extreme periods
        is_crisis = actual_vol > 20
        marker = "🔥" if is_crisis else "  "
        
        print(f"{date_str:<12} | {actual_price:<12.1f} | {actual_vol:<10.1f} | {vol_f6:<8.1f} | {vol_f12:<8.1f} | {vol_f24:<8.1f} {marker}")
        
    print("-" * 89)
    
    # Check correlations in 2025 to see if XGBoost VOL scores actually tracked Actual VOL jumps
    valid_df = df_2025.dropna(subset=['SP500_VOL_12_Close', 'SP500_M1980_VOL_12_Close_F12'])
    if len(valid_df) > 0:
        corr_f6 = valid_df['SP500_VOL_12_Close'].corr(valid_df['SP500_M1980_VOL_12_Close_F6'])
        corr_f12 = valid_df['SP500_VOL_12_Close'].corr(valid_df['SP500_M1980_VOL_12_Close_F12'])
        corr_f24 = valid_df['SP500_VOL_12_Close'].corr(valid_df['SP500_M1980_VOL_12_Close_F24'])
        print(f"Correlation between Actual VOL and Predicted VOL_F6 : {corr_f6:.3f}")
        print(f"Correlation between Actual VOL and Predicted VOL_F12: {corr_f12:.3f}")
        print(f"Correlation between Actual VOL and Predicted VOL_F24: {corr_f24:.3f}")

if __name__ == '__main__':
    analyze_2025_volatility()
