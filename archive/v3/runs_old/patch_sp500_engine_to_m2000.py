import nbformat as nbf

filepath = '/Users/jwlee/project/pred_model/V3/SP500_Interactive_Viewer.ipynb'

with open(filepath, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)
    
for cell in nb.cells:
    if cell.cell_type == 'code':
        code = cell.source
        
        # 1. 미래 시뮬레이션 및 엔진 스코어 참조 변경 (M1980 -> M2000)
        code = code.replace("'SP500_M1980_F24'", "'SP500_M2000_F24'")
        
        # 2. 범례 라벨 변경
        code = code.replace("'M1980 F24 Single Score'", "'M2000 F24 Single Score'")
        
        # 3. 가속도(Velocity) 및 파동 계산용 F12 엔진도 M2000으로 교체 (중요도 24.2% 반영)
        code = code.replace("'SP500_M1980_F12'", "'SP500_M2000_F12'")
        
        cell.source = code
            
with open(filepath, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("✅ SP500 Interactive Viewer updated to use M2000 engine (F24/F12)!")
