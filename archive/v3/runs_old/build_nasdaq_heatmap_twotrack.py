import pandas as pd
import numpy as np
from hmmlearn import hmm

filepath = '/Users/jwlee/project/pred_model/V3/models/NASDAQ.csv'
df = pd.read_csv(filepath)
df['Date'] = pd.to_datetime(df['Date'])

# -------------------------------------------------------------
# Step 1: 3대 핵심 지표 히트맵 스코어 계산 (Trend_Score_Final)
# -------------------------------------------------------------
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

# 지표 1: VOL4 균형형 (W=8, TH=2.0, Ign=6)
vol_col = 'NASDAQ_M1980_VOL4_F6' if 'NASDAQ_M1980_VOL4_F6' in df.columns else df.columns[-1]
vol_data = df[vol_col].fillna(100.0).values
r_vol = pd.Series(vol_data).rolling(8).mean().fillna(100.0).values
states_1 = filter_blocks(np.where(r_vol <= 2.0, 0, 1), 6)

# 지표 2: D4_Gen_Long (1980장기 - 2000장기, W=12, TH=-32.0, Ign=2)
d4_data = (df['NASDAQ_M1980_F24'] - df['NASDAQ_M2000_F24']).fillna(0).values
r_d4 = pd.Series(d4_data).rolling(12).mean().fillna(0).values
states_2 = filter_blocks(np.where(r_d4 <= -32.0, 0, 1), 2)

# 지표 3: D5_Cross_1 (1980단기 - 2000장기, W=12, TH=-36.0, Ign=2)
d5_data = (df['NASDAQ_M1980_F12'] - df['NASDAQ_M2000_F24']).fillna(0).values
r_d5 = pd.Series(d5_data).rolling(12).mean().fillna(0).values
states_3 = filter_blocks(np.where(r_d5 <= -36.0, 0, 1), 2)

# 위험(0) 판정을 내린 지표 개수 합산 (최대 3점)
heatmap_score = (states_1 == 0).astype(int) + (states_2 == 0).astype(int) + (states_3 == 0).astype(int)
df['Trend_Score_Final'] = heatmap_score

# -------------------------------------------------------------
# Step 2: HMM 기반 Two-Track 파동 상태 추출 (순수 모델 데이터만 사용)
# -------------------------------------------------------------
# 종가(Close)에 전혀 의존하지 않고 오직 M1980_F12 단기 예측값의 변화율만으로 HMM을 학습시킵니다.
f12_vel = df['NASDAQ_M1980_F12'].diff(4).fillna(0) # 4주 변화량

# 1차원 데이터를 2차원으로 변환
X = f12_vel.values.reshape(-1, 1)

model = hmm.GaussianHMM(n_components=2, covariance_type="full", n_iter=1000, random_state=42)
model.fit(X)
states = model.predict(X)

# 상태 라벨 정렬: F12 속도 평균이 더 높은 쪽을 '1(상승파동)'으로 간주
mean_vel_0 = f12_vel[states == 0].mean()
mean_vel_1 = f12_vel[states == 1].mean()

if mean_vel_0 > mean_vel_1:
    states = 1 - states # Swap

df['NASDAQ_TwoTrack_State'] = states

print(f"✅ Step 2: NASDAQ F12 Single-Feature HMM Two-Track 상태 분리 완료 (상태1 속도: {max(mean_vel_0, mean_vel_1):.2f}, 상태0 속도: {min(mean_vel_0, mean_vel_1):.2f})")

# CSV 저장
df.to_csv(filepath, index=False)
print(f"💾 데이터 업데이트 완료: {filepath}")
