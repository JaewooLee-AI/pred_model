import pandas as pd

def main():
    df = pd.read_csv('../../V3/models/NASDAQ_rebuilt_dtw.csv', index_col='Date', parse_dates=True)
    df = df.sort_index()
    
    # Backfill the features if needed
    cols_to_fill = ['NASDAQ_M1980_F12', 'NASDAQ_M1980_F24', 'NASDAQ_M2000_F12', 'NASDAQ_M2000_F24', 'NASDAQ_M1980_F6', 'NASDAQ_M2000_F6', 'NASDAQ_M1980_VOL4_F6']
    for c in cols_to_fill:
        if c in df.columns:
            df[c] = df[c].ffill().bfill()
            
    # For NASDAQ_Close, we don't backfill future values here because we want to predict them, 
    # but we can fill small gaps in the past
    
    df.to_csv('outputs/nasdaq_v15_backcasted.csv')
    print("Prep complete. Saved to outputs/nasdaq_v15_backcasted.csv")

if __name__ == '__main__':
    main()
