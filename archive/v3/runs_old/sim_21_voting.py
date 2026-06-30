import pandas as pd
import numpy as np
import time

filepath = '/Users/jwlee/project/pred_model/V3/models/SP500.csv'
df = pd.read_csv(filepath)
df['Date'] = pd.to_datetime(df['Date'])

# 7가지 지표 생성
vol_col = 'SP500_M1980_VOL4_F6' if 'SP500_M1980_VOL4_F6' in df.columns else df.columns[-2]
indicators = {
    'VOL4_F6': df[vol_col],
    'D1_1980_Acc': df['SP500_M1980_F12'] - df['SP500_M1980_F24'],
    'D2_2000_Acc': df['SP500_M2000_F12'] - df['SP500_M2000_F24'],
    'D3_Gen_Short': df['SP500_M1980_F12'] - df['SP500_M2000_F12'],
    'D4_Gen_Long': df['SP500_M1980_F24'] - df['SP500_M2000_F24'],
    'D5_Cross_1': df['SP500_M1980_F12'] - df['SP500_M2000_F24'],
    'D6_Cross_2': df['SP500_M1980_F24'] - df['SP500_M2000_F12']
}

mask_lehman = (df['Date'] >= '2008-01-01') & (df['Date'] <= '2008-12-31')
mask_covid = (df['Date'] >= '2020-02-15') & (df['Date'] <= '2020-04-30')

roll_ws = list(range(2, 13))  # 2~12
ignores = list(range(2, 13))  # 2~12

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
print("  SP500 21-Model Voting Ensemble 1차 시뮬레이터 가동 (3~12주 파동 모델)")
print("==================================================================================")

top_models = []
start_time = time.time()

for name, s_data in indicators.items():
    print(f"\n[ 시뮬레이션 진행 중: {name} ]")
    
    # 임계값 설정: VOL은 양수, Diff는 음수
    if name == 'VOL4_F6':
        ths = np.arange(0, 15.5, 0.5)
        is_vol = True
    else:
        ths = np.arange(0, -62.0, -2.0)
        is_vol = False
        
    best_results = []
    data_arr = s_data.fillna(0 if not is_vol else 100.0).values
    
    for w in roll_ws:
        rolled_data = pd.Series(data_arr).rolling(w).mean().fillna(0 if not is_vol else 100.0).values
        for th in ths:
            raw_states = np.where(rolled_data <= th, 0, 1)
            for ign in ignores:
                filtered_states, final_blocks = filter_blocks(raw_states, ign)
                zero_blocks = [b[1] for b in final_blocks if b[0] == 0]
                
                if len(zero_blocks) == 0: continue
                
                # 핵심 조건: 3주 ~ 12주 파동
                valid_zeros = [l for l in zero_blocks if 3 <= l <= 12]
                if len(valid_zeros) > 0:
                    hit_lehman = np.any(filtered_states[mask_lehman] == 0)
                    hit_covid = np.any(filtered_states[mask_covid] == 0)
                    
                    # 3~12주 파편이 많을수록 가산점
                    # 13주 이상이거나 2주 이하인 쓰레기 블록은 감점
                    bad_zeros = [l for l in zero_blocks if l < 3 or l > 12]
                    score = len(valid_zeros) * 10 + (20 if hit_lehman else 0) + (10 if hit_covid else 0) - (len(bad_zeros) * 5)
                    
                    if len(bad_zeros) > 10: continue # 조건 미달
                        
                    best_results.append({
                        'Name': name, 'W': w, 'TH': th, 'Ignore': ign,
                        'Score': score,
                        'States': filtered_states
                    })
                    
    # 중복 타임라인 제거하며 상위 3개 추출
    best_results.sort(key=lambda x: x['Score'], reverse=True)
    top_3 = []
    seen_states = []
    for res in best_results:
        is_duplicate = False
        for seen in seen_states:
            if np.array_equal(res['States'], seen):
                is_duplicate = True; break
        if not is_duplicate:
            top_3.append(res)
            seen_states.append(res['States'])
        if len(top_3) == 3: break
            
    top_models.extend(top_3)
    
    for i, res in enumerate(top_3):
        print(f"  {i+1}등) Roll={res['W']}, TH={res['TH']}, Ignore={res['Ignore']} | Score: {res['Score']}")

print(f"\n총 {len(top_models)}개의 앙상블 모델 추출 완료. (소요 시간: {time.time() - start_time:.1f}초)")

# 주 단위 Voting 스코어 산출
# 매주 21개 모델이 판정한 0(위험) 상태를 카운트 (Voting Score: 0 ~ 21)
voting_scores = np.zeros(len(df))

for model in top_models:
    # 해당 모델의 타임라인 중 0(위험)인 곳에 1표씩 더함
    voting_scores += (model['States'] == 0).astype(int)

df['Trend_Voting_Score'] = voting_scores
df.to_csv(filepath, index=False)

print("\n🚀 SP500.csv 파일에 'Trend_Voting_Score' 컬럼이 성공적으로 업데이트 되었습니다!")
print("해당 컬럼은 0~21 사이의 값을 가지며, 수치가 높을수록 21개 파동 모델들이 공통으로 가리키는 강력한 거시 폭락장입니다.")
