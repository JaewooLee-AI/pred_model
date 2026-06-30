import os
import nbformat as nbf
import json

base_path = '/Users/jwlee/project/pred_model/V3'
assets = ['SP500', 'NASDAQ', 'KOSPI', 'GOLD', 'USDKRW']

export_code_snippet = """
# CSV Export Button
export_btn = widgets.Button(
    description='Export Data to CSV',
    button_style='success',
    tooltip='현재 차트에 그려진 구간의 데이터를 CSV로 저장합니다.',
    icon='download'
)

def on_export_clicked(b):
    with out:
        start_year, end_year = year_slider.value
        start_date = f'{start_year}-01-01'
        end_date = f'{end_year}-12-31'
        
        df_plot = df.loc[start_date:end_date].copy()
        if df_plot.empty:
            print("저장할 데이터가 없습니다.")
            return
            
        # 미래 가상 궤적 계산 로직 등은 내부에서 다시 재현하거나 간단히 df에서 뽑을 수 있으나
        # 차트와 동일하게 결측치를 채운 후 내보내기 위함.
        df_plot = df_plot.ffill().bfill()
        
        export_dir = '/Users/jwlee/project/pred_model/V3/exports'
        import os
        os.makedirs(export_dir, exist_ok=True)
        
        # 파일명 지정
        filename = f"{export_dir}/{ASSET_NAME}_plot_data_{start_year}_{end_year}.csv"
        df_plot.to_csv(filename)
        print(f"\\n✅ Data exported successfully to: {filename}")

export_btn.on_click(on_export_clicked)
"""

for asset in assets:
    filepath = os.path.join(base_path, f'{asset}_Interactive_Viewer.ipynb')
    if not os.path.exists(filepath):
        print(f"{filepath} not found. Skipping.")
        continue
        
    with open(filepath, 'r', encoding='utf-8') as f:
        nb = nbf.read(f, as_version=4)
        
    # 코드 셀 찾기
    for cell in nb.cells:
        if cell.cell_type == 'code':
            code = cell.source
            if "display(widgets.VBox([year_slider, out]))" in code:
                # 1. Export 버튼 로직 추가
                snippet_with_name = export_code_snippet.replace('ASSET_NAME', asset)
                
                # 2. display 부분 수정
                code = code.replace("display(widgets.VBox([year_slider, out]))", 
                                    f"{snippet_with_name}\\ndisplay(widgets.VBox([widgets.HBox([year_slider, export_btn]), out]))")
                cell.source = code
                
    with open(filepath, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    
    print(f"Updated {asset} notebook with Export button.")
