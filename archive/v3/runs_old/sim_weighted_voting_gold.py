import pandas as pd
import numpy as np
import time

filepath = '/Users/jwlee/project/pred_model/V3/models/GOLD.csv'
df = pd.read_csv(filepath)
df['Date'] = pd.to_datetime(df['Date'])

vol_col = 'GOLD_M1980_VOL4_F6' if 'GOLD_M1980_VOL4_F6' in df.columns else df.columns[-2]

# D7_1980_F6 추가 (금 특화 변동성 타격)
indicators = {
    'VOL4_F6': df[vol_col],
    'D1_1980_Acc': df['GOLD_M1980_F12'] - df['GOLD_M1980_F24'],
    'D2_2000_Acc': df['GOLD_M2000_F12'] - df['GOLD_M2000_F24'],
    'D3_Gen_Short': df['GOLD_M1980_F12'] - df['GOLD_M2000_F12'],
    'D4_Gen_Long': df['GOLD_M1980_F24'] - df['GOLD_M2000_F24'],
    'D5_Cross_1': df['GOLD_M1980_F12'] - df['GOLD_M2000_F24'],
    'D6_Cross_2': df['GOLD_M1980_F24'] - df['GOLD_M2000_F12'],
    'D7_1980_F6': df['GOLD_M1980_F6']  # 단일 딥러닝 추세 지표 투입
}

# 피처 중요도 기반 가중치 맵핑 (GOLD User's Information Gain 정규화)
# 합계 80.2% -> 100% 비율 환산
feature_weights = {
    'D4_Gen_Long': 0.309,     # M2000_F24 (24.8 / 80.2)
    'D2_2000_Acc': 0.229,     # M2000_F12 (18.4 / 80.2)
    'D1_1980_Acc': 0.195,     # M1980_F24 (15.6 / 80.2)
    'D7_1980_F6':  0.163,     # M1980_F6 (13.1 / 80.2)
    'VOL4_F6':     0.104,     # M1980_VOL4_F6 (8.3 / 80.2)
    'D3_Gen_Short': 0.000,
    'D5_Cross_1': 0.000,
    'D6_Cross_2': 0.000
}

scales = {
    'Short': {'min': 3, 'max': 15, 'weight': 1.0},
    'Medium': {'min': 12, 'max': 30, 'weight': 1.5},
    'Long': {'min': 24, 'max': 60, 'weight': 2.0}
}

mask_lehman = (df['Date'] >= '2008-01-01') & (df['Date'] <= '2008-12-31')
mask_covid = (df['Date'] >= '2020-02-15') & (df['Date'] <= '2020-04-30')

roll_ws = list(range(2, 13))
ignores = list(range(2, 13))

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

print('=== 1. GOLD Weighted Ensemble 연산 시작 ===')
start_time = time.time()
top_models = []

for name, s_data in indicators.items():
    if feature_weights.get(name, 0) == 0:
        continue
        
    is_vol = (name == 'VOL4_F6')
    is_f6_raw = (name == 'D7_1980_F6')
    
    # D7_1980_F6는 확률값(0~100)이므로 임계값 양수 (일반 앙상블은 음수 차분 사용)
    if is_vol or is_f6_raw:
        ths = np.arange(0, 15.5, 0.5) if is_vol else np.arange(40.0, 60.0, 1.0)
    else:
        ths = np.arange(0, -62.0, -2.0)
        
    data_arr = s_data.fillna(0 if not is_vol else 100.0).values
    base_weight = feature_weights[name]
    
    for scale_name, scale_conf in scales.items():
        best_res = None
        best_score = -9999
        min_l, max_l = scale_conf['min'], scale_conf['max']
        
        for w in roll_ws:
            rolled_data = pd.Series(data_arr).rolling(w).mean().fillna(0 if not is_vol else 100.0).values
            for th in ths:
                if is_f6_raw:
                    raw_states = np.where(rolled_data >= th, 0, 1) # F6 값이 높으면(상승장이면) 0(안전)
                else:
                    raw_states = np.where(rolled_data <= th, 0, 1)
                    
                for ign in ignores:
                    filtered_states, final_blocks = filter_blocks(raw_states, ign)
                    zero_blocks = [b[1] for b in final_blocks if b[0] == 0]
                    if len(zero_blocks) == 0: continue
                    
                    valid_zeros = [l for l in zero_blocks if min_l <= l <= max_l]
                    if len(valid_zeros) > 0:
                        hit_lehman = np.any(filtered_states[mask_lehman] == 0)
                        hit_covid = np.any(filtered_states[mask_covid] == 0)
                        bad_zeros = [l for l in zero_blocks if l < min_l or l > max_l]
                        score = len(valid_zeros) * 10 * scale_conf['weight'] - (len(bad_zeros) * 5)
                        if scale_name == 'Short' and hit_covid: score += 20
                        if scale_name == 'Long' and hit_lehman: score += 20
                        
                        max_bad = 15 if scale_name == 'Short' else (8 if scale_name == 'Medium' else 4)
                        if len(bad_zeros) > max_bad: continue
                            
                        if score > best_score:
                            best_score = score
                            best_res = {
                                'States': filtered_states,
                                'Group': name,
                                'Weight': base_weight
                            }
        if best_res:
            top_models.append(best_res)

weighted_voting_scores = np.zeros(len(df))
total_max_weight = 0.0

for model in top_models:
    model_weight = model['Weight']
    # 0(안전/상승)일 때 가중치 부여, 1(위험)일 때 0
    weighted_voting_scores += (model['States'] == 0).astype(float) * model_weight
    total_max_weight += model_weight

# 100점 만점으로 정규화 (최종 확률 점수)
df['Trend_Weighted_Score'] = (weighted_voting_scores / total_max_weight) * 100.0

df.to_csv(filepath, index=False)
print(f'-> GOLD 가중치 앙상블 {len(top_models)}개 모델 도출 및 CSV 저장 완료. (소요: {time.time()-start_time:.1f}초)')
print(f'-> Total Weights Sum: {total_max_weight:.4f}')
