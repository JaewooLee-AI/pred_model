import nbformat as nbf
import os

filepath = '/Users/jwlee/project/pred_model/V3/DX_Interactive_Viewer.ipynb'

if not os.path.exists(filepath):
    print(f"Error: {filepath} not found.")
    exit(1)

with open(filepath, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)

for cell in nb.cells:
    if cell.cell_type == 'code':
        code = cell.source
        
        # 슬라이더 설정치 스케일 대폭 축소 (DX 변동성에 맞게)
        old_slider_1 = "value=2.0,\n    min=0.5,\n    max=10.0,\n    step=0.5,"
        new_slider_1 = "value=0.1,\n    min=0.01,\n    max=2.0,\n    step=0.01,"
        if old_slider_1 in code:
            code = code.replace(old_slider_1, new_slider_1)
        
        old_slider_2 = "value=10.0,\n    min=2.0,\n    max=50.0,\n    step=1.0,"
        new_slider_2 = "value=0.1,\n    min=0.01,\n    max=2.0,\n    step=0.01,"
        if old_slider_2 in code:
            code = code.replace(old_slider_2, new_slider_2)
            
        # 함수 기본 파라미터 값 변경
        code = code.replace("vol_multiplier=2.0", "vol_multiplier=0.1")
        code = code.replace("vol_multiplier=10.0", "vol_multiplier=0.1")
        
        # 혹시 하드코딩된 * 10.0 이 남아있을 경우 
        code = code.replace("np.cumsum(score_diff * 10.0)", "np.cumsum(score_diff * vol_multiplier)")
        code = code.replace("np.cumsum(score_diff * 2.0)", "np.cumsum(score_diff * vol_multiplier)")
        
        cell.source = code

with open(filepath, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print(f"✅ Fixed scaling issues in {filepath}. Volatility slider adjusted to 0.1 for DX!")
