import nbformat as nbf
import re

filepath = '/Users/jwlee/project/pred_model/V3/KOSPI_Interactive_Viewer.ipynb'

with open(filepath, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)

for cell in nb.cells:
    if cell.cell_type == 'code':
        code = cell.source
        
        # 1. 위젯 생성 부분에 vol_slider 추가
        old_slider = """year_slider = widgets.IntRangeSlider(
    value=[2020, 2027],
    min=min_year,
    max=max_year,
    step=1,
    description='Year Range:',
    continuous_update=False,
    layout=widgets.Layout(width='800px')
)"""
        new_slider = """year_slider = widgets.IntRangeSlider(
    value=[2020, 2027],
    min=min_year,
    max=max_year,
    step=1,
    description='Year Range:',
    continuous_update=False,
    layout=widgets.Layout(width='600px')
)

vol_slider = widgets.FloatSlider(
    value=30.0,
    min=5.0,
    max=150.0,
    step=5.0,
    description='Future Volatility (Scale):',
    continuous_update=False,
    layout=widgets.Layout(width='400px'),
    style={'description_width': 'initial'}
)"""
        if old_slider in code:
            code = code.replace(old_slider, new_slider)
            
        # 2. update_plot 파라미터 변경
        if "def update_plot(year_range):" in code:
            code = code.replace("def update_plot(year_range):", "def update_plot(year_range, vol_multiplier=30.0):")
            
        # 3. 시뮬레이션 변동폭 상수(15.0)를 vol_multiplier 변수로 교체
        if "oracle_trajectory = last_close + np.cumsum(score_diff * 15.0)" in code:
            code = code.replace("oracle_trajectory = last_close + np.cumsum(score_diff * 15.0)", "oracle_trajectory = last_close + np.cumsum(score_diff * vol_multiplier)")
            
        # 4. Observer 및 Layout (VBox/HBox) 업데이트
        old_observe = """def on_value_change(change):
    update_plot(change['new'])

year_slider.observe(on_value_change, names='value')"""
        new_observe = """def on_value_change(change):
    update_plot(year_slider.value, vol_slider.value)

year_slider.observe(on_value_change, names='value')
vol_slider.observe(on_value_change, names='value')"""
        if old_observe in code:
            code = code.replace(old_observe, new_observe)

        old_export_call = """display(widgets.VBox([widgets.HBox([year_slider, export_btn]), out]))
update_plot(year_slider.value)"""
        new_export_call = """display(widgets.VBox([widgets.HBox([year_slider, vol_slider, export_btn]), out]))
update_plot(year_slider.value, vol_slider.value)"""
        if old_export_call in code:
            code = code.replace(old_export_call, new_export_call)

        cell.source = code

with open(filepath, 'w', encoding='utf-8') as f:
    nbf.write(nb, f)

print("✅ KOSPI Interactive Viewer updated: Added 'Future Volatility' slider!")
