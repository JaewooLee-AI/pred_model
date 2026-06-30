import os
import yfinance as yf
import pandas as pd
import numpy as np

TICKERS = {
    'SP500': '^GSPC',
    'NASDAQ': '^IXIC',
    'KOSPI': '^KS11',
    'GOLD': 'GC=F',
    '10YUSB': '^TNX',
    'DX': 'DX-Y.NYB',
    'USDKRW': 'USDKRW=X',
    'USDJPY': 'USDJPY=X',
    'USDEUR': 'USDEUR=X',
    'WTI': 'CL=F'
}

def compute_volatilities(df):
    if 'Close' not in df.columns or 'Open' not in df.columns:
        return df
        
    df = df.copy()
    close_returns = df['Close'].astype(float).pct_change()
    open_returns = df['Open'].astype(float).pct_change()
    
    df['VOL_4_Close'] = close_returns.rolling(window=20).std() * np.sqrt(252) * 100.0
    df['VOL_4_Open'] = open_returns.rolling(window=20).std() * np.sqrt(252) * 100.0
    
    df['VOL_12_Close'] = close_returns.rolling(window=60).std() * np.sqrt(252) * 100.0
    df['VOL_12_Open'] = open_returns.rolling(window=60).std() * np.sqrt(252) * 100.0
    
    df['VOL_4_Close'] = df['VOL_4_Close'].bfill().ffill()
    df['VOL_4_Open'] = df['VOL_4_Open'].bfill().ffill()
    df['VOL_12_Close'] = df['VOL_12_Close'].bfill().ffill()
    df['VOL_12_Open'] = df['VOL_12_Open'].bfill().ffill()
    
    return df

def test_update():
    raw_dir = '/Users/jwlee/project/pred_model/data/raw'
    # Test SP500 update
    asset = 'SP500'
    base_filename = '^spx_d.csv'
    base_path = os.path.join(raw_dir, base_filename)
    ticker = TICKERS[asset]
    
    existing_df = pd.read_csv(base_path, index_col='Date', parse_dates=True)
    existing_df = existing_df.sort_index()
    last_date = existing_df.index.max()
    
    start_date = (last_date - pd.Timedelta(days=5)).strftime('%Y-%m-%d')
    new_df = yf.download(ticker, start=start_date)
    if new_df.empty:
        return
        
    if isinstance(new_df.columns, pd.MultiIndex):
        new_df.columns = new_df.columns.get_level_values(0)
        
    new_df = new_df[['Open', 'High', 'Low', 'Close', 'Volume']]
    new_df.index.name = 'Date'
    new_df.index = new_df.index.tz_localize(None) # Strip timezone
    
    # Merge
    for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
        existing_df[col] = pd.to_numeric(existing_df[col], errors='coerce')
        new_df[col] = pd.to_numeric(new_df[col], errors='coerce')
        
    combined_df = new_df.combine_first(existing_df)
    combined_df = combined_df.sort_index()
    
    # Compute volatilities on combined_df
    combined_df = compute_volatilities(combined_df)
    
    print(f"Combined data tail (rows: {len(combined_df)}):")
    print(combined_df[['Open', 'Close', 'VOL_4_Open', 'VOL_4_Close', 'VOL_12_Open', 'VOL_12_Close']].tail(3))

if __name__ == '__main__':
    test_update()
