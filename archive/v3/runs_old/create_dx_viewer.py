import nbformat as nbf
import os

source_path = '/Users/jwlee/project/pred_model/V3/GOLD_Interactive_Viewer.ipynb'
target_path = '/Users/jwlee/project/pred_model/V3/DX_Interactive_Viewer.ipynb'

if not os.path.exists(source_path):
    print(f"Error: Source file {source_path} does not exist.")
    exit(1)

with open(source_path, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)

for cell in nb.cells:
    if cell.cell_type == 'code' or cell.cell_type == 'markdown':
        content = cell.source
        
        # 1. 파일명 및 자산명 치환
        content = content.replace("models/GOLD.csv", "models/DX.csv")
        content = content.replace("GOLD_Interactive_Viewer", "DX_Interactive_Viewer")
        content = content.replace("GOLD_Viewer_Data", "DX_Viewer_Data")
        content = content.replace("GOLD Price", "DX Index")
        content = content.replace("GOLD_Interactive_Result", "DX_Interactive_Result")
        
        # 2. 엔진 주도 지표 치환 (GOLD: M2000 -> DX: M1980)
        content = content.replace("GOLD_M2000_F24", "DX_M1980_F24")
        content = content.replace("GOLD_M2000_F12", "DX_M1980_F12")
        content = content.replace("M2000 F24 Single Score", "M1980 F24 Single Score")
        
        # 3. 설명문구 치환
        content = content.replace("GOLD는 M2000이 1위이므로 M2000을 메인으로 사용", "DX는 M1980이 1위 지배자이므로 M1980을 베이스 엔진으로 사용")
        content = content.replace("★ GOLD 특화:", "★ DX 특화:")
        
        # 4. 자산 이름 단순 치환 (제일 마지막에 수행하여 변수명 오류 방지)
        content = content.replace("GOLD", "DX")
        content = content.replace("Gold", "Dollar Index")
        content = content.replace("gold", "dx")
        
        cell.source = content

with open(target_path, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print(f"✅ Successfully created {target_path} based on GOLD viewer template!")
