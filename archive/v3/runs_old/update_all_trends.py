import pandas as pd
import numpy as np
from hmmlearn import hmm
import os

assets = ['GOLD', 'KOSPI', 'NASDAQ', 'SP500', 'USDKRW']
base_path = '/Users/jwlee/project/pred_model/V3/models/'

def filter_blocks(states, ignore_len):
    if len(states) == 0: return states
    blocks = []
    curr_v, curr_l = states[0], 1
    for v in states[1:]:
        if v == curr_v: curr_l += 1
        else:
            blocks.append([curr_v, curr_l])
            curr_v, curr_l = v, 1
    blocks.append([curr_v, curr_l])
    
    changed = True
    while changed:
        changed = False
        i = 1
        while i < len(blocks) - 1:
            prev_v, prev_l = blocks[i-1]
            curr_v, curr_l = blocks[i]
            next_v, next_l = blocks[i+1]
            if prev_v == 0 and curr_v == 1 and next_v == 0:
                merged_len = prev_l + curr_l + next_l
                if curr_l <= ignore_len and curr_l <= (merged_len * 0.1):
                    blocks[i-1][1] = merged_len
                    del blocks[i:i+2]
                    changed = True
                    continue
            i += 1
            
    res = []
    for v, l in blocks:
        res.extend([v] * l)
    return np.array(res)

for ast in assets:
    filepath = f'{base_path}{ast}.csv'
    if not os.path.exists(filepath):
        continue
        
    df = pd.read_csv(filepath)
    df['Date'] = pd.to_datetime(df['Date'])
    
    # 지표 1: VOL4 균형형 (W=8, TH=2.0, Ign=6)
    vol_col = f'{ast}_M1980_VOL4_F6'
    if vol_col in df.columns:
        vol_data = df[vol_col].fillna(100.0).values
        r_vol = pd.Series(vol_data).rolling(8).mean().fillna(100.0).values
        states_1 = filter_blocks(np.where(r_vol <= 2.0, 0, 1), 6)
    else:
        states_1 = np.ones(len(df)) # 항상 안전(1)
        
    # 지표 2 & 3: M2000이 존재할 때만 계산 (W=12, TH, Ign=2)
    m2000_f24_col = f'{ast}_M2000_F24'
    m1980_f24_col = f'{ast}_M1980_F24'
    m1980_f12_col = f'{ast}_M1980_F12'
    
    if m2000_f24_col in df.columns and m1980_f24_col in df.columns:
        d4_data = (df[m1980_f24_col] - df[m2000_f24_col]).fillna(0).values
        r_d4 = pd.Series(d4_data).rolling(12).mean().fillna(0).values
        states_2 = filter_blocks(np.where(r_d4 <= -32.0, 0, 1), 2)
    else:
        states_2 = np.ones(len(df)) # 항상 안전(1)
        
    if m2000_f24_col in df.columns and m1980_f12_col in df.columns:
        d5_data = (df[m1980_f12_col] - df[m2000_f24_col]).fillna(0).values
        r_d5 = pd.Series(d5_data).rolling(12).mean().fillna(0).values
        states_3 = filter_blocks(np.where(r_d5 <= -36.0, 0, 1), 2)
    else:
        states_3 = np.ones(len(df)) # 항상 안전(1)
        
    # 위험(0) 판정 합산 (최대 3점)
    heatmap_score = (states_1 == 0).astype(int) + (states_2 == 0).astype(int) + (states_3 == 0).astype(int)
    df['Trend_Score_Final'] = heatmap_score
    
    # Two-Track HMM 추출 (오직 M1980_F12 단기 예측값 변화율 사용)
    if m1980_f12_col in df.columns:
        f12_vel = df[m1980_f12_col].diff(4).fillna(0)
        X = f12_vel.values.reshape(-1, 1)
        model = hmm.GaussianHMM(n_components=2, covariance_type="full", n_iter=1000, random_state=42)
        model.fit(X)
        states = model.predict(X)
        
        mean_vel_0 = f12_vel[states == 0].mean()
        mean_vel_1 = f12_vel[states == 1].mean()
        
        if mean_vel_0 > mean_vel_1:
            states = 1 - states
        df[f'{ast}_TwoTrack_State'] = states
        
    df.to_csv(filepath, index=False)
    print(f"✅ {ast} Trend & TwoTrack 업데이트 완료")

