import pandas as pd
import numpy as np

def main():
    df = pd.read_csv('../../V3/models/USDKRW.csv', index_col='Date', parse_dates=True)
    
    # 1. M2000_Available Flag
    # M2000 has NaNs from 1995 to late 2007. We do NOT impute them.
    # We create a binary indicator feature instead.
    df['M2000_Available'] = df['USDKRW_M2000_F12'].notna().astype(int)
    
    # 2. Yield Curve Features (Term Structure Spreads)
    # Using M1980 (Global)
    df['Spread_Term_M1980'] = df['USDKRW_M1980_F24'] - df['USDKRW_M1980_F6']
    df['Convexity_M1980'] = (df['USDKRW_M1980_F24'] - df['USDKRW_M1980_F12']) - (df['USDKRW_M1980_F12'] - df['USDKRW_M1980_F6'])
    
    # Using M2000 (Local)
    df['Spread_Term_M2000'] = df['USDKRW_M2000_F24'] - df['USDKRW_M2000_F6']
    df['Convexity_M2000'] = (df['USDKRW_M2000_F24'] - df['USDKRW_M2000_F12']) - (df['USDKRW_M2000_F12'] - df['USDKRW_M2000_F6'])
    
    # Model Divergence Spread
    df['Spread_Consensus_F12'] = df['USDKRW_M2000_F12'] - df['USDKRW_M1980_F12']
    
    # 3. Volatility-Adjusted Spreads
    vol = df['USDKRW_M1980_VOL4_F6'] + 1e-5
    df['Vol_Adj_Spread_Term_M1980'] = df['Spread_Term_M1980'] / vol
    df['Vol_Adj_Convexity_M1980'] = df['Convexity_M1980'] / vol
    
    # 4. Liquidity Shock Feature (Volatility Acceleration)
    # 1st derivative of Volatility
    df['VOL_Acceleration'] = df['USDKRW_M1980_VOL4_F6'].diff()
    
    df.to_csv('outputs/usdkrw_features.csv')
    print("Feature engineering complete. Saved to outputs/usdkrw_features.csv")

if __name__ == '__main__':
    main()
