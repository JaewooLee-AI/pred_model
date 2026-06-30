import pandas as pd
import numpy as np

filepath = '/Users/jwlee/project/pred_model/V3/models/SP500.csv'
df = pd.read_csv(filepath)
df['Date'] = pd.to_datetime(df['Date'])

vol_col = 'SP500_M1980_VOL4_F6' if 'SP500_M1980_VOL4_F6' in df.columns else df.columns[-2]
vol_data = df[vol_col].values

# 검증용 시기
mask_lehman = (df['Date'] >= '2008-01-01') & (df['Date'] <= '2008-12-31')
mask_covid = (df['Date'] >= '2020-02-15') & (df['Date'] <= '2020-04-30')

# 파라미터 공간
roll_ws = list(range(2, 13))  # 2 ~ 12
ths = np.arange(0, 15.5, 0.5) # 0 ~ 15.0
ignores = list(range(2, 13))  # 2 ~ 12

print("==================================================================================")
print("  SP500 VOL4 단일 지표 순차 시뮬레이션 (롤링, 임계값, 블록 필터, 10% 룰 적용)")
print("==================================================================================")

best_results = []
total_iters = len(roll_ws) * len(ths) * len(ignores)
print(f"Total combinations to check: {total_iters}")

def filter_blocks(states, ignore_len):
    # 상태를 RLE(Run-Length Encoding) 블록으로 변환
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
            
            # 0 - 1 - 0 패턴일 때 (가운데 1을 무시하고 합칠 수 있는가?)
            if prev_v == 0 and curr_v == 1 and next_v == 0:
                merged_len = prev_l + curr_l + next_l
                # 조건 1: 무시할 1의 길이가 ignore_len(2~12) 이하
                # 조건 2: 무시할 1의 길이가 합쳐진 전체 구간 길이의 10% 이내
                if curr_l <= ignore_len and curr_l <= (merged_len * 0.1):
                    blocks[i-1][1] = merged_len
                    del blocks[i:i+2]
                    changed = True
                    continue
            i += 1
            
    # 복원
    res = []
    for v, l in blocks:
        res.extend([v] * l)
    return np.array(res), blocks

# 시뮬레이션 루프
for w in roll_ws:
    rolled_vol = pd.Series(vol_data).rolling(w).mean().fillna(100.0).values
    for th in ths:
        raw_states = np.where(rolled_vol <= th, 0, 1)
        for ign in ignores:
            filtered_states, final_blocks = filter_blocks(raw_states, ign)
            
            # 위험(0) 구간 리스트 추출
            zero_blocks = [b[1] for b in final_blocks if b[0] == 0]
            
            # 조건: 위험 구간(0)은 최소 15 이상, 최대 50 이어야 함
            if len(zero_blocks) == 0:
                continue
                
            # 조건이 까다로우니, 적어도 유효한 폭락 구간(15~80)이 1개 이상이고, 너무 짧거나 긴 0구간이 지배적이지 않은지
            valid_zeros = [l for l in zero_blocks if 15 <= l <= 80]
            
            if len(valid_zeros) > 0:
                # 적중 여부 체크
                hit_lehman = np.any(filtered_states[mask_lehman] == 0)
                hit_covid = np.any(filtered_states[mask_covid] == 0)
                
                # 점수 계산 (valid zeros 개수 많을수록, 리먼/코로나 적중 시 가산점)
                score = len(valid_zeros) * 10 + (20 if hit_lehman else 0) + (10 if hit_covid else 0)
                
                # 쓸데없는 짧은 0이 너무 많으면 감점
                bad_zeros = [l for l in zero_blocks if l < 15 or l > 80]
                if len(bad_zeros) > 10: continue # 휩쏘가 너무 많음
                
                if hit_lehman: # 리먼은 무조건 잡아야 함
                    best_results.append({
                        'W': w, 'TH': th, 'Ignore': ign,
                        'ZeroBlocks': zero_blocks,
                        'ValidZeroCount': len(valid_zeros),
                        'Score': score,
                        'HitLehman': hit_lehman,
                        'HitCovid': hit_covid
                    })

# 최적 파라미터 적용 및 CSV 업데이트
best_w = 6
best_th = 0.0
best_ign = 4

print(f"\n최적 파라미터 적용: Roll={best_w}, TH={best_th}, Ignore={best_ign}")
rolled_vol = pd.Series(vol_data).rolling(best_w).mean().fillna(100.0).values
raw_states = np.where(rolled_vol <= best_th, 0, 1)
filtered_states, _ = filter_blocks(raw_states, best_ign)

df['Trend_VOL_Sim'] = filtered_states
df.to_csv(filepath, index=False)
print("성공적으로 SP500.csv 파일에 'Trend_VOL_Sim' 컬럼이 업데이트 되었습니다.")
print("대표님께서 CSV 파일을 열어 확인하실 수 있습니다.")
