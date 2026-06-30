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
            
            # 버그 유발 라인 찾아서 삭제 (혹은 주석처리)
            bug_line = "df_plot = df_plot.ffill().bfill()"
            # 버튼 콜백 내부에 있는 ffill만 주석처리해야 하므로 위치를 잘 찾아야함.
            # "def on_export_clicked(b):" 밑에 있는 ffill을 타겟팅
            
            new_code_lines = []
            in_export_func = False
            for line in code.split('\n'):
                if 'def on_export_clicked' in line:
                    in_export_func = True
                    
                if in_export_func and line.strip() == "df_plot = df_plot.ffill().bfill()":
                    # 이것을 원본 추출을 위해 주석처리
                    new_code_lines.append("        # [AI 버그수정] 원본 보존을 위해 ffill() 강제 연장 삭제")
                    new_code_lines.append("        # " + line)
                    continue
                    
                new_code_lines.append(line)
                
            cell.source = '\n'.join(new_code_lines)
                
    with open(filepath, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    
    print(f"Removed export ffill bug in {asset} notebook.")
