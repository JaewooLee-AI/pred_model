import nbformat as nbf

filepath = '/Users/jwlee/project/pred_model/V3/KOSPI_Interactive_Viewer.ipynb'

with open(filepath, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)
    
for cell in nb.cells:
    if cell.cell_type == 'code':
        code = cell.source
        
        # 이전 앙상블 점수 로드 로직
        old_code = """# ★ KOSPI 특화: M2000 신뢰도가 높으므로 M2000을 단일 메인 스코어로 지정
if 'Trend_Voting_Score' in df.columns:
    df['Engine_Score'] = (df['Trend_Voting_Score'].fillna(0) / 21.0) * 100.0
else:
    df['Engine_Score'] = df['KOSPI_M2000_F24'].fillna(0)"""

        # 새로운 가중치 스코어 로직
        new_code = """# ★ KOSPI 특화: 피처 중요도 기반 가중 앙상블 (Weighted Ensemble) 스코어 로드
if 'Trend_Weighted_Score' in df.columns:
    df['Engine_Score'] = df['Trend_Weighted_Score'].fillna(0)
elif 'Trend_Voting_Score' in df.columns:
    df['Engine_Score'] = (df['Trend_Voting_Score'].fillna(0) / 21.0) * 100.0
else:
    df['Engine_Score'] = df['KOSPI_M2000_F24'].fillna(0)"""

        if old_code in code:
            code = code.replace(old_code, new_code)
            
        cell.source = code
            
with open(filepath, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("✅ KOSPI Interactive Viewer updated to use Trend_Weighted_Score!")
