import nbformat as nbf
import os

source_path = '/Users/jwlee/project/pred_model/V3/DX_Interactive_Viewer.ipynb'
target_path = '/Users/jwlee/project/pred_model/V3/USDJPY_Interactive_Viewer.ipynb'

if not os.path.exists(source_path):
    print(f"Error: Source file {source_path} does not exist. Cannot create USDJPY Viewer.")
    exit(1)

with open(source_path, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)

for cell in nb.cells:
    if cell.cell_type == 'code' or cell.cell_type == 'markdown':
        content = cell.source
        
        # 1. 파일명 및 자산명 치환
        content = content.replace("models/DX.csv", "models/USDJPY.csv")
        content = content.replace("DX_Interactive_Viewer", "USDJPY_Interactive_Viewer")
        content = content.replace("DX_Viewer_Data", "USDJPY_Viewer_Data")
        content = content.replace("DX Index", "USDJPY Price")
        content = content.replace("DX_Interactive_Result", "USDJPY_Interactive_Result")
        
        # 2. 엔진 주도 지표 치환 (DX: M1980_F24 -> USDJPY: M1980_F12)
        # 평시에는 M1980_F12 단기 수급을 철저히 추종한다고 했으므로 F12를 베이스로 세팅
        content = content.replace("DX_M1980_F24", "USDJPY_M1980_F12")
        content = content.replace("DX_M1980_F12", "USDJPY_M1980_F12")
        content = content.replace("M1980 F24 Single Score", "M1980 F12 Single Score")
        
        # 3. 설명문구 치환
        content = content.replace("DX는 M1980이 1위 지배자이므로 M1980을 베이스 엔진으로 사용", "USDJPY는 단기 수급(M1980)을 추종하므로 USDJPY_M1980_F12를 베이스 엔진으로 사용")
        content = content.replace("★ DX 특화:", "★ USDJPY 특화:")
        
        # 4. 자산 이름 단순 치환 
        content = content.replace("DX", "USDJPY")
        content = content.replace("Dollar Index", "USDJPY")
        content = content.replace("dx", "usdjpy")
        
        cell.source = content

with open(target_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print(f"✅ Successfully created {target_path} based on DX viewer template!")
