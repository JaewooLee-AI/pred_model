import nbformat as nbf

nb = nbf.v4.new_notebook()

code_cell = '''%matplotlib inline
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.dates import date2num
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import ipywidgets as widgets
from IPython.display import display, clear_output
from hmmlearn import hmm

plt.style.use('default')

filepath = '/Users/jwlee/project/pred_model/V3/models/USDKRW.csv'
df = pd.read_csv(filepath)
df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
df.set_index('Date', inplace=True)

last_valid_idx = df['USDKRW_Close'].last_valid_index()

# 앙상블 스코어 (21점 환산 고정)
if 'Trend_Voting_Score' in df.columns:
    df['Engine_Score'] = (df['Trend_Voting_Score'].fillna(0) / 21.0) * 100.0
else:
    df['Engine_Score'] = df['USDKRW_M1980_F24'].fillna(0)

min_year = df.index.year.min()
max_year = df.index.year.max()

year_slider = widgets.IntRangeSlider(
    value=[2020, 2027],
    min=min_year,
    max=max_year,
    step=1,
    description='Year Range:',
    continuous_update=False,
    layout=widgets.Layout(width='800px')
)
out = widgets.Output()

def update_plot(year_range):
    with out:
        clear_output(wait=True)
        start_year, end_year = year_range
        start_date = f'{start_year}-01-01'
        end_date = f'{end_year}-12-31'
        
        df_plot = df.loc[start_date:end_date].copy()
        
        if df_plot.empty:
            print("No data in this range.")
            return
            
        local_last_valid_idx = df_plot['USDKRW_Close'].last_valid_index()

        # 시뮬레이션 (환율 덩치에 맞게 1점당 5.0원 스케일 적용)
        if local_last_valid_idx is not None:
            last_close = df_plot.loc[local_last_valid_idx, 'USDKRW_Close']
            future_mask = df_plot.index > local_last_valid_idx
            
            if future_mask.any():
                future_scores = df_plot.loc[future_mask, 'USDKRW_M1980_F24'].ffill()
                score_diff = future_scores.diff().fillna(0).values
                oracle_trajectory = last_close + np.cumsum(score_diff * 5.0)
                df_plot.loc[future_mask, 'USDKRW_Close'] = oracle_trajectory

        df_plot['USDKRW_Close'] = df_plot['USDKRW_Close'].ffill().bfill()
        if 'Trend_Score_Final' in df_plot.columns:
            df_plot['Trend_Score_Final'] = df_plot['Trend_Score_Final'].ffill().bfill()
        else:
            df_plot['Trend_Score_Final'] = 0

        dates = df_plot.index
        close = df_plot['USDKRW_Close'].values
        heatmap_score = df_plot['Trend_Score_Final'].values
        engine_scores = df_plot['Engine_Score'].values 
        
        # 환율은 M1980을 메인으로 사용 (위험관리에 탁월)
        f24_single_scores = df_plot['USDKRW_M1980_F24'].fillna(0).values
        f12_vel = df_plot['USDKRW_M1980_F12'].diff(4).fillna(0).values 

        if 'USDKRW_TwoTrack_State' in df_plot.columns:
            states = df_plot['USDKRW_TwoTrack_State'].values
        else:
            states = np.where(f12_vel > 0, 1, 0)

        fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(22, 16), gridspec_kw={'height_ratios': [4, 1.5, 1.5]})
        fig.patch.set_facecolor('white')
        fig.subplots_adjust(hspace=0.08)

        # fill_between 배경
        alpha_map = {0: 0.0, 1: 0.15, 2: 0.3, 3: 0.5}
        for ax in [ax1, ax2, ax3]:
            ax.axhline(0, color='none') 
            for score_val in [1, 2, 3]:
                mask_score = (heatmap_score == score_val)
                ax.fill_between(dates, -99999, 999999, where=mask_score, facecolor='red', alpha=alpha_map[score_val], step='mid', lw=0)

            ax.set_xlim(pd.to_datetime(start_date), pd.to_datetime(end_date))
            ax.grid(True, alpha=0.3, linestyle=':')
            
            if local_last_valid_idx is not None and local_last_valid_idx < dates[-1]:
                ax.axvline(local_last_valid_idx, color='blue', linestyle='--', linewidth=2, alpha=0.7)

        # 패널 1: 주가
        points = np.array([date2num(dates), close]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)

        colors = ['limegreen' if s == 1 else 'orangered' for s in states[:-1]]
        lc = LineCollection(segments, colors=colors, linewidths=3, alpha=0.9)
        ax1.add_collection(lc)

        ax1.set_ylim(np.nanmin(close) * 0.95, np.nanmax(close) * 1.05)
        ax1.set_title(f"[USDKRW] Velocity Wave & Macro Heatmap ({start_date} ~ {end_date})", fontsize=20, fontweight='bold', color='black', pad=15)
        ax1.set_ylabel("Exchange Rate (KRW/USD)", fontsize=14, color='black')
        ax1.tick_params(labelbottom=False, colors='black')

        custom_legend_elements = [
            Line2D([0], [0], color='limegreen', lw=3, label='Wave (+): Momentum Rising (Green)'),
            Line2D([0], [0], color='orangered', lw=3, label='Wave (-): Momentum Falling (Red)'),
            Patch(facecolor='red', alpha=0.15, label='Heatmap: Weak Risk (Score 1)'),
            Patch(facecolor='red', alpha=0.3, label='Heatmap: Mid Risk (Score 2)'),
            Patch(facecolor='red', alpha=0.5, label='Heatmap: Strong Risk (Score 3)')
        ]
        if local_last_valid_idx is not None and local_last_valid_idx < dates[-1]:
            custom_legend_elements.append(Line2D([0], [0], color='blue', lw=2, linestyle='--', label='Prediction Future Start'))
        ax1.legend(handles=custom_legend_elements, loc='upper left', fontsize=12, framealpha=0.9)

        # 패널 2: 듀얼 스코어 (앙상블 + F24 단일)
        ax2.plot(dates, engine_scores, color='deepskyblue', lw=2.5, label='Ensemble Voting Score')
        ax2.fill_between(dates, engine_scores, 0, color='deepskyblue', alpha=0.1)
        ax2.plot(dates, f24_single_scores, color='purple', linestyle='-.', lw=1.5, alpha=0.8, label='M1980 F24 Single Score')

        ax2.axhline(60, color='lightsalmon', linestyle=':', alpha=0.7, label='Overbought (60+)')
        ax2.axhline(40, color='lightgreen', linestyle=':', alpha=0.7, label='Oversold (40-)')
        
        ax2.set_ylim(-5, 105)
        ax2.set_title("Auto-Selected Macro Trend Score (Probability of Upside)", fontsize=14, fontweight='bold')
        ax2.set_ylabel("Score (%)", fontsize=12)
        ax2.tick_params(labelbottom=False, colors='black')
        ax2.legend(loc='upper right', fontsize=10)

        # 패널 3: 가속도
        ax3.fill_between(dates, 0, f12_vel, where=(f12_vel >= 0), step='mid', color='limegreen', alpha=0.7, label='Accel (+)')
        ax3.fill_between(dates, 0, f12_vel, where=(f12_vel < 0), step='mid', color='orangered', alpha=0.7, label='Accel (-)')
        ax3.axhline(0, color='gray', lw=1, alpha=0.5)
        
        max_accel = np.nanmax(np.abs(f12_vel)) + 5
        ax3.set_ylim(-max_accel, max_accel)
        
        ax3.set_title("Momentum Acceleration Pressure (F12 Velocity)", fontsize=14, fontweight='bold')
        ax3.set_ylabel("Acceleration", fontsize=12)
        ax3.tick_params(colors='black')
        ax3.legend(loc='upper right', fontsize=10)

        plt.tight_layout()
        plt.show()

def on_value_change(change):
    update_plot(change['new'])

year_slider.observe(on_value_change, names='value')

display(widgets.VBox([year_slider, out]))
update_plot(year_slider.value)
'''

nb['cells'] = [
    nbf.v4.new_markdown_cell('# USDKRW Interactive Viewer (Hybrid Master Edition)\n\n이 노트북은 원달러 환율(USDKRW) 예측을 위한 하이브리드 뷰어입니다.\n\n- **기반 엔진**: 극단적 위험(환율 급등) 시 강력한 방어력을 보여주는 M1980 엔진을 기반으로 설계되었습니다.\n- **미래 주가 시뮬레이션**: 환율의 변동폭을 고려하여 1점당 5원(KRW) 변동 스케일을 적용했습니다.\n- **앙상블 투표 점수 탑재**: USDKRW 전용 앙상블 분석 파이프라인에서 추출된 점수 중첩 적용\n- **스코어 중첩 비교**: 앙상블 스코어(파란 면적)와 단일 딥러닝 스코어(보라색 점선)의 정교한 듀얼 라인 비교\n- **배경 시차 제로화**: `fill_between(step="mid")` 로직 적용'),
    nbf.v4.new_code_cell(code_cell)
]

with open('/Users/jwlee/project/pred_model/V3/USDKRW_Interactive_Viewer.ipynb', 'w') as f:
    nbf.write(nb, f)
print('-> USDKRW_Interactive_Viewer.ipynb 노트북 생성 완료!')
