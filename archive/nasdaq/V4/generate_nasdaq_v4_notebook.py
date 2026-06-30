import nbformat as nbf

nb = nbf.v4.new_notebook()

code = """
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display
from matplotlib.patches import Patch
import warnings
warnings.filterwarnings('ignore')

print("데이터를 불러오고 처리하는 중입니다. 잠시만 기다려주세요...")

# 데이터 로드
df = pd.read_csv('outputs/nasdaq_v4_final_inference.csv')
df['Date'] = pd.to_datetime(df['Date'])

print(f"Loaded NASDAQ V4 (Triple-Barrier) Inference Data: {len(df)} rows")

date_range_slider = widgets.SelectionRangeSlider(
    options=[d.date() for d in df['Date']],
    index=(0, len(df)-1),
    description='기간 선택',
    layout={'width': '800px'}
)

def plot_comparison(start_date, end_date):
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)
    
    sub_df = df[(df['Date'] >= start_date) & (df['Date'] <= end_date)].copy()
    
    if len(sub_df) < 5:
        print("선택한 구간의 데이터가 너무 적습니다.")
        return
        
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12), gridspec_kw={'height_ratios': [2, 1.5]})
    
    # 1. Price and Regime
    ax1.plot(sub_df['Date'], sub_df['NASDAQ_Close'], color='black', linewidth=1.5, label='NASDAQ Close')
    
    for i in range(len(sub_df) - 1):
        x1, x2 = sub_df['Date'].iloc[i], sub_df['Date'].iloc[i+1]
        
        bull_prob = sub_df['NASDAQ_V4_Bull_Prob'].iloc[i]
        bear_prob = sub_df['NASDAQ_V4_Bear_Prob'].iloc[i]
        
        if pd.isna(bull_prob): continue
        
        # Determine dominant regime
        is_bull = bull_prob > bear_prob and bull_prob > 0.4
        is_bear = bear_prob > bull_prob and bear_prob > 0.4
        is_future = pd.isna(sub_df['NASDAQ_Close'].iloc[i])
        
        if is_bull:
            color = 'lightgreen'
            alpha = 0.4
        elif is_bear:
            color = 'lightcoral'
            alpha = 0.5
        else:
            color = 'lightgray' # Sideways / Unclear
            alpha = 0.3
            
        hatch = '////' if is_future else 'none'
        ax1.axvspan(x1, x2, color=color, alpha=alpha, hatch=hatch, edgecolor='none')
        
    green_patch = Patch(color='lightgreen', alpha=0.4, label='Dominant Bull (TP Hit)')
    red_patch = Patch(color='lightcoral', alpha=0.5, label='Dominant Bear (SL Hit)')
    gray_patch = Patch(color='lightgray', alpha=0.3, label='Sideways (Time Limit)')
    future_patch = Patch(facecolor='white', hatch='////', edgecolor='black', label='Future Unknown Data')
    
    handles, labels = ax1.get_legend_handles_labels()
    handles.extend([green_patch, red_patch, gray_patch, future_patch])
    ax1.legend(handles=handles)
    ax1.set_title(f'NASDAQ V4 (Triple-Barrier) Regime Prediction | {start_date.date()} ~ {end_date.date()}')
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(start_date, end_date)
    
    # 2. Probability and V-Shape Triggers
    ax2.plot(sub_df['Date'], sub_df['NASDAQ_V4_Bull_Prob'], label='Bull (TP) Probability', color='purple', linewidth=2)
    ax2.plot(sub_df['Date'], sub_df['NASDAQ_V4_Bear_Prob'], label='Bear (SL) Probability', color='red', alpha=0.5, linewidth=1.5)
    ax2.axhline(0.5, color='gray', linestyle='--')
    
    v_shape_dates = sub_df[sub_df['V_Shape_Recovery_Flag'] == 1]['Date']
    for d in v_shape_dates:
        ax2.axvline(d, color='red', linestyle=':', alpha=0.8, linewidth=2, label='V-Shape Recovery Signal' if d == v_shape_dates.iloc[0] else "")
        
    ax2.set_title('Bull vs Bear Probability & V-Shape Triggers')
    ax2.set_ylabel('Probability')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(start_date, end_date)
    ax2.set_ylim(-0.05, 1.05)
    
    plt.tight_layout()
    plt.show()

out = widgets.Output()

def update_plot(change):
    start, end = change.new
    out.clear_output(wait=True)
    with out:
        plot_comparison(start, end)
        
date_range_slider.observe(update_plot, names='value')

display(date_range_slider)
display(out)

# Initialize plot
with out:
    plot_comparison(date_range_slider.value[0], date_range_slider.value[1])
"""

md = """# 🚀 NASDAQ V4 Triple-Barrier Method Dashboard

### 📌 아키텍처 개요 (PDF 가이드라인 반영)
이 노트북은 기존의 HMM 방식 대신 **삼중 장벽 방법론(Triple-Barrier Method)**을 타겟 라벨링에 적용한 모델입니다.
* **시간 제한(Vertical Barrier)**: 12주
* **익절 장벽(Upper Barrier)**: +2.0 × 변동성
* **손절 장벽(Lower Barrier)**: -2.0 × 변동성
* **XGBoost Classification**: 3개의 클래스(0=하락, 1=상승, 2=횡보)를 예측하는 `multi:softprob` 모델 구조를 통해 코로나 폭락장처럼 짧고 굵은 하락과, 2026년의 잠재적 조정을 더욱 민감하게 잡아내도록 설계되었습니다.

아래 슬라이더를 통해 과거부터 미래 구간(2027년 5월)까지 **익절 확률(Bull)**과 **손절 확률(Bear)** 간의 치열한 줄다리기를 확인해 보세요!
"""

code_csv = """
# CSV 확인
df_export = df[['Date', 'NASDAQ_Close', 'Target_Regime', 'NASDAQ_V4_Bull_Prob', 'NASDAQ_V4_Bear_Prob', 'V_Shape_Recovery_Flag']].copy()
df_export.tail(15)
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(md),
    nbf.v4.new_code_cell(code),
    nbf.v4.new_markdown_cell("### 💾 하위 데이터 확인\n미래 2026-2027 구간의 확률값 등을 확인합니다."),
    nbf.v4.new_code_cell(code_csv)
]

with open('NASDAQ_V4_Dashboard.ipynb', 'w') as f:
    nbf.write(nb, f)
print("Notebook generated: NASDAQ_V4_Dashboard.ipynb")
