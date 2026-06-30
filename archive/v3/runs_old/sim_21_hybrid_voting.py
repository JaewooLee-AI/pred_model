import pandas as pd
import numpy as np
import time

filepath = '/Users/jwlee/project/pred_model/V3/models/SP500.csv'
df = pd.read_csv(filepath)
df['Date'] = pd.to_datetime(df['Date'])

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

print("==================================================================================")
print("  SP500 Multi-Scale Hybrid Voting (단/중/장기 21개 모델 앙상블)")
print("==================================================================================")

top_models = []
start_time = time.time()

for name, s_data in indicators.items():
    print(f"\n[ 시뮬레이션 진행 중: {name} ]")
    is_vol = (name == 'VOL4_F6')
    ths = np.arange(0, 15.5, 0.5) if is_vol else np.arange(0, -62.0, -2.0)
    data_arr = s_data.fillna(0 if not is_vol else 100.0).values
    
    # 스케일별로 1개씩 최적의 조합을 찾음
    for scale_name, scale_conf in scales.items():
        best_res = None
        best_score = -9999
        min_l, max_l = scale_conf['min'], scale_conf['max']
        
        for w in roll_ws:
            rolled_data = pd.Series(data_arr).rolling(w).mean().fillna(0 if not is_vol else 100.0).values
            for th in ths:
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
                        
                        # 스코어 계산: 유효 구간이 많을수록 좋음, 휩쏘(bad_zeros) 감점
                        # 장기 모델의 경우 코로나를 못 잡아도 되므로 유연하게 적용
                        score = len(valid_zeros) * 10 * scale_conf['weight'] - (len(bad_zeros) * 5)
                        if scale_name == 'Short' and hit_covid: score += 20
                        if scale_name == 'Long' and hit_lehman: score += 20
                        
                        # 휩쏘 허용치: 단기는 10개, 장기는 3개 등 스케일별 차등
                        max_bad = 15 if scale_name == 'Short' else (8 if scale_name == 'Medium' else 4)
                        if len(bad_zeros) > max_bad: continue
                            
                        if score > best_score:
                            best_score = score
                            best_res = {
                                'Name': name, 'Scale': scale_name, 'W': w, 'TH': th, 'Ignore': ign,
                                'Score': score, 'States': filtered_states, 'ValidCount': len(valid_zeros)
                            }
                            
        if best_res:
            top_models.append(best_res)
            print(f"  - [{scale_name}] Roll={best_res['W']}, TH={best_res['TH']}, Ign={best_res['Ignore']} | Valid: {best_res['ValidCount']}개")
        else:
            print(f"  - [{scale_name}] 조건 만족 파라미터 없음")

print(f"\n총 {len(top_models)}개의 앙상블 모델 추출 완료. (소요 시간: {time.time() - start_time:.1f}초)")

# 주 단위 Voting 스코어 산출
voting_scores = np.zeros(len(df))
for model in top_models:
    voting_scores += (model['States'] == 0).astype(int)

df['Trend_Voting_Score'] = voting_scores
df.to_csv(filepath, index=False)

print("\n🚀 SP500.csv 파일에 'Trend_Voting_Score' 컬럼이 성공적으로 업데이트 되었습니다!")

# 주요 폭락장 성과 검증 출력
periods = {
    '닷컴 버블 (2000-09 ~ 2002-12)': ('2000-09-01', '2002-12-31'),
    '리먼 폭락 (2008-01 ~ 2009-06)': ('2008-01-01', '2009-06-30'),
    '코로나 폭락 (2020-02 ~ 2020-04)': ('2020-02-01', '2020-04-30'),
    '인플레 하락 (2022-01 ~ 2022-12)': ('2022-01-01', '2022-12-31'),
    '미래 예측장 (2026-06 ~ 2027-06)': ('2026-06-01', '2027-06-30')
}

print('\n========== Hybrid Voting Score (0~21) 최고점 성과 ==========')
for p_name, (start, end) in periods.items():
    mask = (df['Date'] >= start) & (df['Date'] <= end)
    if len(df[mask]) > 0:
        print(f"[{p_name}] 최고 투표수: {df[mask]['Trend_Voting_Score'].max():.0f}표")

print('\n[최근 대세 상승장 휩쏘 확인]')
mask_bull = (df['Date'] >= '2013-01-01') & (df['Date'] <= '2013-12-31')
print(f"2013년 대세 상승장 최고 투표수: {df[mask_bull]['Trend_Voting_Score'].max():.0f}표")
