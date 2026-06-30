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
df = pd.read_csv('outputs/nasdaq_v3_final_inference.csv')
df['Date'] = pd.to_datetime(df['Date'])

print(f"Loaded NASDAQ V3 Inference Data: {len(df)} rows")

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
        
        prob = sub_df['NASDAQ_V3_Bull_Prob'].iloc[i]
        if pd.isna(prob): continue
        
        is_up = prob >= 0.5
        is_future = pd.isna(sub_df['NASDAQ_Close'].iloc[i])
        
        color = 'lightgreen' if is_up else 'lightcoral'
        alpha = 0.4 if is_up else 0.5
        hatch = '////' if is_future else 'none'
        ax1.axvspan(x1, x2, color=color, alpha=alpha, hatch=hatch, edgecolor='none')
        
    green_patch = Patch(color='lightgreen', alpha=0.4, label='Predicted Bull (Regime 1)')
    red_patch = Patch(color='lightcoral', alpha=0.5, label='Predicted Bear (Regime 0)')
    future_patch = Patch(facecolor='white', hatch='////', edgecolor='black', label='Future Unknown Data')
    
    handles, labels = ax1.get_legend_handles_labels()
    handles.extend([green_patch, red_patch, future_patch])
    ax1.legend(handles=handles)
    ax1.set_title(f'NASDAQ V3 Price & HMM Regime Prediction | {start_date.date()} ~ {end_date.date()}')
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(start_date, end_date)
    
    # 2. Probability and V-Shape Triggers
    ax2.plot(sub_df['Date'], sub_df['NASDAQ_V3_Bull_Prob'], label='Bull Regime Probability', color='purple', linewidth=2)
    ax2.axhline(0.5, color='gray', linestyle='--')
    
    v_shape_dates = sub_df[sub_df['V_Shape_Recovery_Flag'] == 1]['Date']
    for d in v_shape_dates:
        ax2.axvline(d, color='red', linestyle=':', alpha=0.8, linewidth=2, label='V-Shape Recovery Signal' if d == v_shape_dates.iloc[0] else "")
        
    ax2.set_title('Bull Probability & V-Shape Triggers')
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

md = """# 🚀 NASDAQ V3 Prediction Dashboard

### 📌 아키텍처 개요 (PDF 가이드라인 반영)
이 노트북은 `NASDAQ_v3.pdf`의 방법론을 완벽히 구현한 최종 결과물입니다.
* **HMM 라벨링**: 과거의 주가 수익률과 변동성을 바탕으로 비지도 학습(Unsupervised)을 수행하여, 상승장(Bull=1)과 하락장(Bear=0)을 자동으로 정의했습니다.
* **XGBoost Classification**: 평탄화(Flat) 외삽 오류를 막기 위해 회귀가 아닌 확률 분류(Probability) 모델을 사용합니다. 
* **V자 반등 지표**: 모델이 폭락장에서 V자 반등을 인식할 수 있도록 변동성(VOL4_F6)의 변화율과 50주 이격도(DMA) 등 파생 피처를 활용했습니다.
* **SHAP 가지치기**: 하위 20% 쓰레기 노이즈 피처를 과감히 잘라내어 과적합을 방지한 최정예 모델입니다.

아래 슬라이더를 조절하여 과거부터 **미래 구간(2027년 5월)까지** HMM 체제 확률 예측과 V자 반등 신호를 인터랙티브하게 확인해 보세요!
*(미래 구간은 빗금 무늬로 표시됩니다)*
"""

code_csv = """
# CSV 확인
df_export = df[['Date', 'NASDAQ_Close', 'NASDAQ_V3_Bull_Prob', 'V_Shape_Recovery_Flag']].copy()
df_export.tail(10)
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(md),
    nbf.v4.new_code_cell(code),
    nbf.v4.new_markdown_cell("### 💾 하위 데이터 확인\n미래 2026-2027 구간의 확률값 등을 확인합니다."),
    nbf.v4.new_code_cell(code_csv)
]

with open('NASDAQ_V3_Dashboard.ipynb', 'w') as f:
    nbf.write(nb, f)
print("Notebook generated: NASDAQ_V3_Dashboard.ipynb")
