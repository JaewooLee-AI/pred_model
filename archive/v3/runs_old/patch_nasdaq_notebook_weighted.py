import nbformat as nbf

filepath = '/Users/jwlee/project/pred_model/V3/NASDAQ_Interactive_Viewer.ipynb'

with open(filepath, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)
    
for cell in nb.cells:
    if cell.cell_type == 'code':
        code = cell.source
        
        # 1. 이전 단순 투표 로직 블록을 가중치(Weighted) 투표 로직 블록으로 변경
        old_code = """# 앙상블 스코어 백분율화
if 'Trend_Voting_Score' in df.columns:
    df['Engine_Score'] = (df['Trend_Voting_Score'].fillna(0) / 21.0) * 100.0
else:
    df['Engine_Score'] = df['NASDAQ_M1980_F24'].fillna(0)"""

        new_code = """# NASDAQ 고유 특징: 피처 중요도 기반 가중 앙상블 (Weighted Ensemble) 스코어 로드
if 'Trend_Weighted_Score' in df.columns:
    df['Engine_Score'] = df['Trend_Weighted_Score'].fillna(0)
elif 'Trend_Voting_Score' in df.columns:
    df['Engine_Score'] = (df['Trend_Voting_Score'].fillna(0) / 21.0) * 100.0
else:
    df['Engine_Score'] = df['NASDAQ_M1980_F24'].fillna(0)"""

        if old_code in code:
            code = code.replace(old_code, new_code)
        
        # 2. 나스닥은 M1980이 1위이므로 베이스 엔진이 확실하게 M1980_F24/F12로 설정되어 있는지 보장
        # 만약 우연히 M2000이 박혀있다면 M1980으로 교체.
        code = code.replace("'NASDAQ_M2000_F24'", "'NASDAQ_M1980_F24'")
        code = code.replace("'M2000 F24 Single Score'", "'M1980 F24 Single Score'")
        code = code.replace("'NASDAQ_M2000_F12'", "'NASDAQ_M1980_F12'")
            
        cell.source = code
            
with open(filepath, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("✅ NASDAQ Interactive Viewer updated to use Trend_Weighted_Score and enforce M1980 engine!")
