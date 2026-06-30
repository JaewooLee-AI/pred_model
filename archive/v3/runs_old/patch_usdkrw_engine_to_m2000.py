import nbformat as nbf

filepath = '/Users/jwlee/project/pred_model/V3/USDKRW_Interactive_Viewer.ipynb'

with open(filepath, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)
    
for cell in nb.cells:
    if cell.cell_type == 'code':
        code = cell.source
        
        # 1. 뷰어 시뮬레이션 및 비교선 베이스를 M1980에서 M2000으로 교체
        code = code.replace("'USDKRW_M1980_F24'", "'USDKRW_M2000_F24'")
        code = code.replace("'M1980 F24 Single Score'", "'M2000 F24 Single Score'")
        
        # 2. 파동(Velocity) 및 가속도 베이스 교체
        code = code.replace("'USDKRW_M1980_F12'", "'USDKRW_M2000_F12'")
        
        cell.source = code
            
with open(filepath, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("✅ USDKRW Interactive Viewer updated to use M2000 engine for simulation and velocity!")
