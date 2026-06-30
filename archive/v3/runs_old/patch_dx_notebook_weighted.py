import nbformat as nbf
import os

filepath = '/Users/jwlee/project/pred_model/V3/DX_Interactive_Viewer.ipynb'

if not os.path.exists(filepath):
    print(f"Warning: {filepath} not found. Skipping notebook patch.")
else:
    with open(filepath, 'r', encoding='utf-8') as f:
        nb = nbf.read(f, as_version=4)

    for cell in nb.cells:
        if cell.cell_type == 'code':
            code = cell.source
            
            # 1. 이전 앙상블 점수 로드 로직
            old_score_load = """# 앙상블 스코어
if 'Trend_Voting_Score' in df.columns:
    df['Engine_Score'] = (df['Trend_Voting_Score'].fillna(0) / 21.0) * 100.0
else:
    df['Engine_Score'] = df['DX_M1980_F24'].fillna(0)"""
            new_score_load = """# ★ DX 특화: 피처 중요도 기반 가중 앙상블 (Weighted Ensemble) 스코어 로드
if 'Trend_Weighted_Score' in df.columns:
    df['Engine_Score'] = df['Trend_Weighted_Score'].fillna(0)
elif 'Trend_Voting_Score' in df.columns:
    df['Engine_Score'] = (df['Trend_Voting_Score'].fillna(0) / 21.0) * 100.0
else:
    df['Engine_Score'] = df['DX_M1980_F24'].fillna(0)"""
            if old_score_load in code:
                code = code.replace(old_score_load, new_score_load)
            
            # (만약 파일 내에 이미 다른 형태로 선언되어 있다면 대비)
            if "df['Engine_Score'] = df['DX_M1980_F24']" in code and "Trend_Weighted_Score" not in code:
                 code = code.replace("df['Engine_Score'] = df['DX_M1980_F24']", new_score_load)

            # 2. 위젯 부분에 vol_slider 추가
            old_slider = """year_slider = widgets.IntRangeSlider(
    value=[2020, 2027],
    min=min_year,
    max=max_year,
    step=1,
    description='Year Range:',
    continuous_update=False,
    layout=widgets.Layout(width='800px')
)
out = widgets.Output()"""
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
    value=2.0,
    min=0.5,
    max=10.0,
    step=0.5,
    description='Future Volatility (Scale):',
    continuous_update=False,
    layout=widgets.Layout(width='400px'),
    style={'description_width': 'initial'}
)
out = widgets.Output()"""
            if old_slider in code:
                code = code.replace(old_slider, new_slider)

            # 3. update_plot 파라미터 변경
            if "def update_plot(year_range):" in code:
                code = code.replace("def update_plot(year_range):", "def update_plot(year_range, vol_multiplier=2.0):")

            # 4. 시뮬레이션 로직 변경
            # DX는 스케일이 다르므로 10.0 대신 기본 multiplier를 적용했을 수 있음
            if "oracle_trajectory = last_close + np.cumsum(score_diff * 10.0)" in code:
                code = code.replace("oracle_trajectory = last_close + np.cumsum(score_diff * 10.0)", "oracle_trajectory = last_close + np.cumsum(score_diff * vol_multiplier)")
            elif "oracle_trajectory = last_close + np.cumsum(score_diff * 2.0)" in code:
                code = code.replace("oracle_trajectory = last_close + np.cumsum(score_diff * 2.0)", "oracle_trajectory = last_close + np.cumsum(score_diff * vol_multiplier)")
            elif "oracle_trajectory = last_close + np.cumsum(score_diff)" in code:
                code = code.replace("oracle_trajectory = last_close + np.cumsum(score_diff)", "oracle_trajectory = last_close + np.cumsum(score_diff * vol_multiplier)")

            # 5. Observer 및 UI 레이아웃 업데이트
            old_observe = """def on_value_change(change):
    update_plot(change['new'])

year_slider.observe(on_value_change, names='value')"""
            new_observe = """def on_value_change(change):
    update_plot(year_slider.value, vol_slider.value)

year_slider.observe(on_value_change, names='value')
vol_slider.observe(on_value_change, names='value')"""
            if old_observe in code:
                code = code.replace(old_observe, new_observe)

            old_export = """display(widgets.VBox([widgets.HBox([year_slider, export_btn]), out]))
update_plot(year_slider.value)"""
            new_export = """display(widgets.VBox([widgets.HBox([year_slider, vol_slider, export_btn]), out]))
update_plot(year_slider.value, vol_slider.value)"""
            if old_export in code:
                code = code.replace(old_export, new_export)

            cell.source = code

    with open(filepath, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)

    print("✅ DX Interactive Viewer updated: Weighted Score loaded and Volatility slider added!")
