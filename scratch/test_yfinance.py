import yfinance as yf
import pandas as pd

tickers = {
    'SP500': '^GSPC',
    'NASDAQ': '^IXIC',
    'KOSPI': '^KS11',
    'GOLD': 'GC=F',
    '10YUSB': '^TNX',
    'DX': 'DX-Y.NYB',
    'USDKRW': 'USDKRW=X',
    'USDJPY': 'USDJPY=X',
    'USDEUR_EUR_X': 'EUR=X',
    'USDEUR_USDEUR_X': 'USDEUR=X',
    'WTI': 'CL=F'
}

start_date = '2026-05-20'
end_date = '2026-06-05'

for name, ticker in tickers.items():
    try:
        df = yf.download(ticker, start=start_date, end=end_date)
        print(f"=== {name} ({ticker}) ===")
        if not df.empty:
            print(df[['Open', 'High', 'Low', 'Close']].tail(3))
        else:
            print("Empty DataFrame")
    except Exception as e:
        print(f"Error {name}: {e}")
    print()
