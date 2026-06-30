import nbformat as nbf

filepath = '/Users/jwlee/project/pred_model/V3/GOLD_Interactive_Viewer.ipynb'

with open(filepath, 'r', encoding='utf-8') as f:
    nb = nbf.read(f, as_version=4)

for cell in nb.cells:
    if cell.cell_type == 'code':
        code = cell.source
        
        # 1. 이전 앙상블 점수 로드 로직
        old_score_load = """# 앙상블 스코어 (GOLD도 만장일치 기준 21점 비율 고정)
if 'Trend_Voting_Score' in df.columns:
    df['Engine_Score'] = (df['Trend_Voting_Score'].fillna(0) / 21.0) * 100.0
else:
    df['Engine_Score'] = df['GOLD_M1980_F24'].fillna(0)"""
        new_score_load = """# ★ GOLD 특화: 피처 중요도 기반 가중 앙상블 (Weighted Ensemble) 스코어 로드
if 'Trend_Weighted_Score' in df.columns:
    df['Engine_Score'] = df['Trend_Weighted_Score'].fillna(0)
elif 'Trend_Voting_Score' in df.columns:
    df['Engine_Score'] = (df['Trend_Voting_Score'].fillna(0) / 21.0) * 100.0
else:
    df['Engine_Score'] = df['GOLD_M2000_F24'].fillna(0)"""
        if old_score_load in code:
            code = code.replace(old_score_load, new_score_load)

        # 2. 엔진 교체 (M1980 -> M2000: 골드의 1위 지배력이 M2000이므로 베이스를 교체)
        code = code.replace("'GOLD_M1980_F24'", "'GOLD_M2000_F24'")
        code = code.replace("'GOLD_M1980_F12'", "'GOLD_M2000_F12'")
        code = code.replace("'M1980 F24 Single Score'", "'M2000 F24 Single Score'")
        code = code.replace("GOLD는 기본적으로 M1980을 메인으로 사용", "GOLD는 M2000이 1위이므로 M2000을 메인으로 사용")

        # 3. 위젯 부분에 vol_slider 추가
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
    value=10.0,
    min=2.0,
    max=50.0,
    step=1.0,
    description='Future Volatility (Scale):',
    continuous_update=False,
    layout=widgets.Layout(width='400px'),
    style={'description_width': 'initial'}
)
out = widgets.Output()"""
        if old_slider in code:
            code = code.replace(old_slider, new_slider)

        # 4. update_plot 파라미터 변경
        if "def update_plot(year_range):" in code:
            code = code.replace("def update_plot(year_range):", "def update_plot(year_range, vol_multiplier=10.0):")

        # 5. 시뮬레이션 로직 변경
        if "oracle_trajectory = last_close + np.cumsum(score_diff * 10.0)" in code:
            code = code.replace("oracle_trajectory = last_close + np.cumsum(score_diff * 10.0)", "oracle_trajectory = last_close + np.cumsum(score_diff * vol_multiplier)")

        # 6. Observer 및 UI 레이아웃 업데이트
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

print("✅ GOLD Interactive Viewer updated: Engine set to M2000, Weighted Score loaded, and Volatility slider added!")
