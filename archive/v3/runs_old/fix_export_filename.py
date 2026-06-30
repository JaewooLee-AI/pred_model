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
            # 버그가 있는 부분: f"{export_dir}/{SP500}_plot_data_{start_year}_{end_year}.csv"
            bug_str = f'f"{{export_dir}}/{{{asset}}}_plot_data_{{start_year}}_{{end_year}}.csv"'
            fix_str = f'f"{{export_dir}}/{asset}_plot_data_{{start_year}}_{{end_year}}.csv"'
            
            if bug_str in code:
                code = code.replace(bug_str, fix_str)
            
            # 혹시 따옴표가 다를 경우를 대비한 쌍따옴표/홑따옴표 방어 코드
            bug_str_single = f"f'{{export_dir}}/{{{asset}}}_plot_data_{{start_year}}_{{end_year}}.csv'"
            fix_str_single = f"f'{{export_dir}}/{asset}_plot_data_{{start_year}}_{{end_year}}.csv'"
            if bug_str_single in code:
                code = code.replace(bug_str_single, fix_str_single)

            # 더 단순한 치환: "/{SP500}_" -> "/SP500_"
            simple_bug = f"/{{{asset}}}_"
            simple_fix = f"/{asset}_"
            if simple_bug in code:
                code = code.replace(simple_bug, simple_fix)
                
            cell.source = code
                
    with open(filepath, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    
    print(f"Fixed f-string bug in {asset} notebook.")
