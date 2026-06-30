import os
import nbformat as nbf

base_path = '/Users/jwlee/project/pred_model/V3'
assets = ['SP500', 'NASDAQ', 'KOSPI', 'GOLD', 'USDKRW']

for asset in assets:
    filepath = os.path.join(base_path, f'{asset}_Interactive_Viewer.ipynb')
    if not os.path.exists(filepath):
        continue
        
    with open(filepath, 'r', encoding='utf-8') as f:
        nb = nbf.read(f, as_version=4)
        
    for cell in nb.cells:
        if cell.cell_type == 'code':
            code = cell.source
            # 백슬래시 n 문자가 리터럴로 들어가서 생긴 에러를 실제 개행으로 바꿉니다.
            if '\\ndisplay' in code:
                code = code.replace('\\ndisplay', '\ndisplay')
            # 혹은 이스케이프가 이중으로 꼬여 그냥 \ndisplay 라고 텍스트로 적혔을 수 있습니다.
            if r'\ndisplay' in code:
                code = code.replace(r'\ndisplay', '\ndisplay')
                
            cell.source = code
                
    with open(filepath, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    
    print(f"Fixed Syntax Error in {asset} notebook.")
