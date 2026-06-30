import nbformat as nbf

filepath = '/Users/jwlee/project/pred_model/V3/SP500_Interactive_Viewer.ipynb'

with open(filepath, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)
    
for cell in nb.cells:
    if cell.cell_type == 'code':
        code = cell.source
        
        # 이전 코드 블록
        old_code = """# S&P500 고유 특징: 21개 앙상블 투표 모델 스코어 백분율화
if 'Trend_Voting_Score' in df.columns:
    df['Engine_Score'] = (df['Trend_Voting_Score'].fillna(0) / 21.0) * 100.0
else:
    df['Engine_Score'] = df['SP500_M1980_F24'].fillna(0)"""

        # 새로운 가중치 적용 코드 블록
        new_code = """# S&P500 고유 특징: 피처 중요도 기반 가중 앙상블 (Weighted Ensemble) 스코어 로드
if 'Trend_Weighted_Score' in df.columns:
    df['Engine_Score'] = df['Trend_Weighted_Score'].fillna(0)
elif 'Trend_Voting_Score' in df.columns:
    df['Engine_Score'] = (df['Trend_Voting_Score'].fillna(0) / 21.0) * 100.0
else:
    df['Engine_Score'] = df['SP500_M1980_F24'].fillna(0)"""

        if old_code in code:
            code = code.replace(old_code, new_code)
            
        cell.source = code
            
with open(filepath, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("✅ SP500 Interactive Viewer updated to use Trend_Weighted_Score!")
