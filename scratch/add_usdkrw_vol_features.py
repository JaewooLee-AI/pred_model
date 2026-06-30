import pandas as pd
import numpy as np
import os

def add_volatility(file_path):
    print(f"Processing {file_path}...")
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return
        
    df = pd.read_csv(file_path, index_col=0, parse_dates=True)
    
    # 일간 수익률 계산
    ret_close = df['Close'].pct_change()
    ret_open = df['Open'].pct_change()
    
    # 20거래일(4주) 연율화 표준편차 (VOL4)
    vol_4_close = ret_close.rolling(window=20).std() * np.sqrt(252) * 100
    vol_4_open = ret_open.rolling(window=20).std() * np.sqrt(252) * 100
    
    # 기존 데이터프레임에 컬럼 추가 (결측치 bfill)
    df['VOL_4_Close'] = vol_4_close
    df['VOL_4_Open'] = vol_4_open
    
    df.bfill(inplace=True)
    
    # 저장
    df.to_csv(file_path)
    print(f"Successfully updated {file_path} with VOL_4_Close and VOL_4_Open")

if __name__ == "__main__":
    add_volatility('datasets/usdkrw_d_1980.csv')
    add_volatility('datasets/usdkrw_d_2000.csv')
