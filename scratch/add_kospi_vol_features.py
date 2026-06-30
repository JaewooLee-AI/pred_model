import pandas as pd
import numpy as np

def add_volatility(file_path):
    print(f"Processing {file_path}...")
    df = pd.read_csv(file_path, index_col=0, parse_dates=True)
    
    # 일간 수익률 계산
    ret_close = df['Close'].pct_change()
    ret_open = df['Open'].pct_change()
    
    # 20거래일(4주) 연율화 표준편차
    vol_4_close = ret_close.rolling(window=20).std() * np.sqrt(252) * 100
    vol_4_open = ret_open.rolling(window=20).std() * np.sqrt(252) * 100
    
    # 60거래일(12주) 연율화 표준편차
    vol_12_close = ret_close.rolling(window=60).std() * np.sqrt(252) * 100
    vol_12_open = ret_open.rolling(window=60).std() * np.sqrt(252) * 100
    
    # 기존 컬럼명과 호환되게 추가
    df['VOL_4_Close'] = vol_4_close
    df['VOL_4_Open'] = vol_4_open
    
    # 일부 파일은 KOSPI_VOL... 이름을 쓸 수도 있으므로 추가
    df['KOSPI_VOL_12_Close'] = vol_12_close
    df['KOSPI_VOL_12_Open'] = vol_12_open
    df['VOL_12_Close'] = vol_12_close
    df['VOL_12_Open'] = vol_12_open
    
    # 초기 결측치는 bfill
    df.bfill(inplace=True)
    
    df.to_csv(file_path)
    print(f"Finished {file_path}. Columns added: VOL_4_Close, VOL_4_Open, VOL_12_Close, VOL_12_Open")

if __name__ == "__main__":
    add_volatility('datasets/^kospi_d_1980.csv')
    add_volatility('datasets/^kospi_d_2000.csv')
