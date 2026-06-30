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
df = pd.read_csv('outputs/sp500_v12_final_inference.csv')
df['Date'] = pd.to_datetime(df['Date'])

print(f"Loaded SP500 V10 Inference Data: {len(df)} rows")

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
    ax1.plot(sub_df['Date'], sub_df['SP500_Close'], color='black', linewidth=1.5, label='SP500 Close')
    
    for i in range(len(sub_df) - 1):
        x1, x2 = sub_df['Date'].iloc[i], sub_df['Date'].iloc[i+1]
        
        final_sig = sub_df['Final_Signal'].iloc[i]
        
        if pd.isna(final_sig): continue
        
        is_bull = final_sig == 1
        is_neutral = final_sig == 0
        is_future = pd.isna(sub_df['SP500_Close'].iloc[i])
        
        color = 'lightgreen' if is_bull else 'lightgray'
        alpha = 0.4 if is_bull else 0.2
        hatch = '////' if is_future else 'none'
        ax1.axvspan(x1, x2, color=color, alpha=alpha, hatch=hatch, edgecolor='none')
        
    green_patch = Patch(color='lightgreen', alpha=0.4, label='Bull (Invest)')
    gray_patch = Patch(color='lightgray', alpha=0.2, label='Neutral/Bear (Cash)')
    future_patch = Patch(facecolor='white', hatch='////', edgecolor='black', label='Future Unknown Data')
    
    handles, labels = ax1.get_legend_handles_labels()
    handles.extend([green_patch, gray_patch, future_patch])
    ax1.legend(handles=handles)
    ax1.set_title(f'SP500 V10 (Hybrid + Meta-Labeling) Prediction | {start_date.date()} ~ {end_date.date()}')
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(start_date, end_date)
    
    # 2. Probability and Signals
    ax2.plot(sub_df['Date'], sub_df['Primary_Prob_Bull'], label='1st Model Bull Prob (XGBoost)', color='blue', linewidth=1.5, alpha=0.7)
    ax2.plot(sub_df['Date'], sub_df['Meta_Prob'], label='2nd Meta Model Confidence (RF)', color='purple', linewidth=2)
    ax2.axhline(0.5, color='gray', linestyle='--')
    
    ax2.set_title('Primary Probability vs Meta-Labeling Confidence')
    ax2.set_ylabel('Probability')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(start_date, end_date)
    ax2.set_ylim(-0.05, 1.05)
    
    plt.tight_layout()
    plt.savefig('outputs/SP500_V13_Pure_F12_F24_Prediction_Chart.png')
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

md = """# 🚀 SP500 V10 Hybrid + Meta-Labeling Dashboard

### 📌 아키텍처 개요 (PDF 가이드라인 반영)
이 노트북은 `SP500_v3.pdf`의 기관 투자자급 고도화 방법론을 반영한 SP500 V10 대시보드입니다.
* **1. 결측치 백캐스팅(Backcasting)**: 1997년 IMF 외환위기 데이터를 온전히 학습하기 위해 M2000 결측치를 머신러닝으로 과거 복원했습니다.
* **2. 삼중 장벽(Triple-Barrier)**: SP500의 박스권 및 V자 급반등 특성을 포착하기 위해 실제 트레이딩 로직의 익절/손절 장벽을 레이블로 사용합니다.
* **3. 하이브리드 아키텍처(1차 모델)**: 선형 회귀(Logistic)의 "추세"와 XGBoost의 "비선형 잔차"를 중첩시켜 장기 외삽 불가 현상(Flat Prediction)을 해결했습니다.
* **4. 메타 레이블링(2차 모델)**: Random Forest를 2차 모델로 투입하여 1차 모델의 오답(False Positive) 신뢰도를 평가합니다. 승률이 50% 미만이면 관망(Neutral)합니다.

아래 슬라이더를 통해 과거 IMF, 금융위기, 코로나 사태부터 **미래 구간(2027년 5월)**까지 2단 필터링의 결과를 확인해 보세요!
"""

code_csv = """
# CSV 확인
df_export = df[['Date', 'SP500_Close', 'Primary_Prob_Bull', 'Meta_Prob', 'Final_Signal']].copy()
df_export.tail(15)
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(md),
    nbf.v4.new_code_cell(code),
    nbf.v4.new_markdown_cell("### 💾 하위 데이터 확인\n미래 2026-2027 구간의 확률값 등을 확인합니다."),
    nbf.v4.new_code_cell(code_csv)
]

with open('SP500_V13_Pure_F12_F24_Dashboard.ipynb', 'w') as f:
    nbf.write(nb, f)
print("Notebook generated: SP500_V13_Pure_F12_F24_Dashboard.ipynb")
