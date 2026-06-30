import nbformat as nbf

filepath = '/Users/jwlee/project/pred_model/V3/USDKRW_Interactive_Viewer.ipynb'

with open(filepath, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)
    
for cell in nb.cells:
    if cell.cell_type == 'code':
        code = cell.source
        
        # 이전 단순 투표 로직 블록
        old_code = """# 앙상블 스코어 (21점 환산 고정)
if 'Trend_Voting_Score' in df.columns:
    df['Engine_Score'] = (df['Trend_Voting_Score'].fillna(0) / 21.0) * 100.0
else:
    df['Engine_Score'] = df['USDKRW_M1980_F24'].fillna(0)"""

        # 새로운 가중치(Weighted) 투표 로직 블록
        new_code = """# USDKRW 고유 특징: 피처 중요도 기반 가중 앙상블 (Weighted Ensemble) 스코어 로드
if 'Trend_Weighted_Score' in df.columns:
    df['Engine_Score'] = df['Trend_Weighted_Score'].fillna(0)
elif 'Trend_Voting_Score' in df.columns:
    df['Engine_Score'] = (df['Trend_Voting_Score'].fillna(0) / 21.0) * 100.0
else:
    df['Engine_Score'] = df['USDKRW_M1980_F24'].fillna(0)"""

        if old_code in code:
            code = code.replace(old_code, new_code)
            
        cell.source = code
            
with open(filepath, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("✅ USDKRW Interactive Viewer updated to use Trend_Weighted_Score!")
