import pandas as pd

def main():
    df = pd.read_csv('../../V3/models/USDKRW_rebuilt_50rep.csv', index_col='Date', parse_dates=True)
    df = df.sort_index()
    
    # Backfill the features if needed
    cols_to_fill = ['USDKRW_M1980_F12', 'USDKRW_M1980_F24', 'USDKRW_M2000_F12', 'USDKRW_M2000_F24', 'USDKRW_M1980_F6', 'USDKRW_M2000_F6', 'USDKRW_M1980_VOL4_F6']
    for c in cols_to_fill:
        if c in df.columns:
            df[c] = df[c].ffill().bfill()
            
    # For USDKRW_Close, we don't backfill future values here because we want to predict them, 
    # but we can fill small gaps in the past
    
    df.to_csv('outputs/usdkrw_v15_backcasted.csv')
    print("Prep complete. Saved to outputs/usdkrw_v15_backcasted.csv")

if __name__ == '__main__':
    main()
