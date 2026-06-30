import pandas as pd
import numpy as np
import time

filepath = '/Users/jwlee/project/pred_model/V3/models/SP500.csv'
df = pd.read_csv(filepath)
df['Date'] = pd.to_datetime(df['Date'])

# 6가지 미분값 생성
diffs = {
    'D1_1980_Acc': df['SP500_M1980_F12'] - df['SP500_M1980_F24'],
    'D2_2000_Acc': df['SP500_M2000_F12'] - df['SP500_M2000_F24'],
    'D3_Gen_Short': df['SP500_M1980_F12'] - df['SP500_M2000_F12'],
    'D4_Gen_Long': df['SP500_M1980_F24'] - df['SP500_M2000_F24'],
    'D5_Cross_1': df['SP500_M1980_F12'] - df['SP500_M2000_F24'],
    'D6_Cross_2': df['SP500_M1980_F24'] - df['SP500_M2000_F12']
}

# 마스크
mask_lehman = (df['Date'] >= '2008-01-01') & (df['Date'] <= '2008-12-31')
mask_covid = (df['Date'] >= '2020-02-15') & (df['Date'] <= '2020-04-30')

# 파라미터 그리드
roll_ws = list(range(2, 13))  # 2 ~ 12
ths = np.arange(0, -62.0, -2.0) # 0, -2, -4, ..., -60
ignores = list(range(2, 13))  # 2 ~ 12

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
    return np.array(res), blocks

print("==================================================================================")
print("  SP500 6-Differentials 독립 시뮬레이션 시작")
print("==================================================================================")

top_candidates = {}

start_time = time.time()

for name, s_data in diffs.items():
    print(f"\n[ 시뮬레이션 진행 중: {name} ]")
    best_results = []
    data_arr = s_data.fillna(0).values
    
    for w in roll_ws:
        rolled_data = pd.Series(data_arr).rolling(w).mean().fillna(0).values
        for th in ths:
            # 미분값이 작을수록(음수로 깊을수록) 위험이므로 <= th
            raw_states = np.where(rolled_data <= th, 0, 1)
            for ign in ignores:
                filtered_states, final_blocks = filter_blocks(raw_states, ign)
                zero_blocks = [b[1] for b in final_blocks if b[0] == 0]
                
                if len(zero_blocks) == 0: continue
                    
                valid_zeros = [l for l in zero_blocks if 15 <= l <= 80]
                if len(valid_zeros) > 0:
                    hit_lehman = np.any(filtered_states[mask_lehman] == 0)
                    hit_covid = np.any(filtered_states[mask_covid] == 0)
                    
                    # 점수: 유효블록수*10 + 리먼*20 + 코로나*10
                    # 감점: 너무 많은 휩쏘나 거대 블록
                    bad_zeros = [l for l in zero_blocks if l < 15 or l > 80]
                    score = len(valid_zeros) * 10 + (20 if hit_lehman else 0) + (10 if hit_covid else 0) - (len(bad_zeros) * 5)
                    
                    # 휩쏘가 5개 이상이면 버림
                    if len(bad_zeros) > 5: continue
                        
                    best_results.append({
                        'W': w, 'TH': th, 'Ignore': ign,
                        'Score': score,
                        'ZeroBlocks': zero_blocks,
                        'HitLehman': hit_lehman, 'HitCovid': hit_covid,
                        'States': filtered_states
                    })
    
    # 지표별 상위 3개 도출
    best_results.sort(key=lambda x: x['Score'], reverse=True)
    top_3 = []
    
    # 똑같은 타임라인(States)을 가지는 중복 결과 제거
    seen_states = []
    for res in best_results:
        is_duplicate = False
        for seen in seen_states:
            if np.array_equal(res['States'], seen):
                is_duplicate = True
                break
        if not is_duplicate:
            top_3.append(res)
            seen_states.append(res['States'])
        if len(top_3) == 3: break
            
    top_candidates[name] = top_3
    
    for i, res in enumerate(top_3):
        print(f"  {i+1}등) Roll={res['W']}, TH={res['TH']}, Ignore={res['Ignore']} | Score: {res['Score']}")
        print(f"       -> {res['ZeroBlocks']}")

print(f"\n총 소요 시간: {time.time() - start_time:.1f}초")
