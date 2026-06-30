import pandas as pd
import numpy as np

def compute_rsi(data, window=14):
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi

def compute_bb_width(data, window=20, num_std=2):
    rolling_mean = data.rolling(window=window).mean()
    rolling_std = data.rolling(window=window).std()
    upper_band = rolling_mean + (rolling_std * num_std)
    lower_band = rolling_mean - (rolling_std * num_std)
    return (upper_band - lower_band) / rolling_mean

def main():
    df = pd.read_csv('../../V3/models/NASDAQ.csv', index_col='Date', parse_dates=True)
    
    # 1. Is_Post_2007 (Dummy Variable)
    # M2000 data starts around 2007-12-21
    df['Is_Post_2007'] = (df.index >= '2007-12-01').astype(int)
    
    # 2. Term Structure Spreads
    df['Spread_M1980_F12_F6'] = df['NASDAQ_M1980_F12'] - df['NASDAQ_M1980_F6']
    df['Spread_M1980_F24_F12'] = df['NASDAQ_M1980_F24'] - df['NASDAQ_M1980_F12']
    
    # M2000 features will be NaN before 2007, pandas automatically handles this
    df['Spread_M2000_F12_F6'] = df['NASDAQ_M2000_F12'] - df['NASDAQ_M2000_F6']
    df['Spread_M2000_F24_F12'] = df['NASDAQ_M2000_F24'] - df['NASDAQ_M2000_F12']
    
    # Consensus Spread
    df['Spread_Consensus_F12'] = df['NASDAQ_M2000_F12'] - df['NASDAQ_M1980_F12']
    
    # 3. V-Shaped Recovery Features
    df['Vol_Delta_4W'] = df['NASDAQ_M1980_VOL4_F6'].diff(4)
    df['DMA_50'] = (df['NASDAQ_Close'] / df['NASDAQ_Close'].rolling(50).mean()) - 1
    df['RSI_14'] = compute_rsi(df['NASDAQ_Close'], 14)
    df['BB_Width_20'] = compute_bb_width(df['NASDAQ_Close'], 20)
    
    # Save the engineered dataset
    df.to_csv('outputs/nasdaq_v3_features.csv')
    print("Features generated and saved to outputs/nasdaq_v3_features.csv")

if __name__ == '__main__':
    main()
