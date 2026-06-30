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

df = pd.read_csv('outputs/usdkrw_final_inference.csv')
df['Date'] = pd.to_datetime(df['Date'])

print(f"Loaded USDKRW V1 Inference Data: {len(df)} rows")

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
        
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 15), gridspec_kw={'height_ratios': [2, 1, 1]})
    
    # 1. Price and Regime
    ax1.plot(sub_df['Date'], sub_df['USDKRW_Close'], color='black', linewidth=1.5, label='USDKRW Close')
    
    for i in range(len(sub_df) - 1):
        x1, x2 = sub_df['Date'].iloc[i], sub_df['Date'].iloc[i+1]
        
        final_sig = sub_df['Primary_Signal'].iloc[i]
        
        if pd.isna(final_sig): continue
        
        is_bull = final_sig == 1
        is_future = pd.isna(sub_df['USDKRW_Close'].iloc[i])
        
        color = 'lightcoral' if is_bull else 'lightblue'
        alpha = 0.4 if is_bull else 0.2
        hatch = '////' if is_future else 'none'
        ax1.axvspan(x1, x2, color=color, alpha=alpha, hatch=hatch, edgecolor='none')
        
    red_patch = Patch(color='lightcoral', alpha=0.4, label='Bull/Up (Invest)')
    blue_patch = Patch(color='lightblue', alpha=0.2, label='Neutral/Down (Cash)')
    future_patch = Patch(facecolor='white', hatch='////', edgecolor='black', label='Future Unknown Data')
    
    handles, labels = ax1.get_legend_handles_labels()
    handles.extend([red_patch, blue_patch, future_patch])
    ax1.legend(handles=handles)
    ax1.set_title(f'USDKRW V1 (Dual Ensemble + Liquidity Shock) Prediction | {start_date.date()} ~ {end_date.date()}')
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(start_date, end_date)
    
    # 2. Probability and Signals
    ax2.plot(sub_df['Date'], sub_df['Global_Prob_Bull'], label='Global Model (M1980) Prob', color='gray', linewidth=1, alpha=0.5)
    ax2.plot(sub_df['Date'], sub_df['Local_Prob_Bull'], label='Local Model (M2000) Prob', color='orange', linewidth=1, alpha=0.5)
    ax2.plot(sub_df['Date'], sub_df['Final_Prob_Bull'], label='Final Blended Prob', color='red', linewidth=2)
    ax2.axhline(0.5, color='black', linestyle='--')
    
    ax2.set_title('Dual Ensemble Probability (Global vs Local)')
    ax2.set_ylabel('Upward Probability')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(start_date, end_date)
    ax2.set_ylim(-0.05, 1.05)
    
    # 3. Liquidity & Volatility Features
    ax3.plot(sub_df['Date'], sub_df['HMM_Prob_Shock'], label='HMM Liquidity Shock Prob', color='purple', linewidth=1.5)
    ax3.bar(sub_df['Date'], sub_df['VOL_Acceleration'], label='Volatility Acceleration', color='orange', alpha=0.5)
    ax3.axhline(0.5, color='gray', linestyle='--')
    ax3.set_title('Liquidity Shock Indicators (HMM Regime & Vol Acceleration)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.set_xlim(start_date, end_date)
    
    plt.tight_layout()
    plt.savefig('outputs/USDKRW_V1_Prediction_Chart.png')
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

with out:
    plot_comparison(date_range_slider.value[0], date_range_slider.value[1])
"""

md = """# 💱 USDKRW V1 Dual-Ensemble Dashboard

### 📌 아키텍처 개요 (PDF 가이드라인 반영)
이 노트북은 `USDKRW 미래 예측 모델링 가이드라인.pdf`의 환율 특화 방법론을 반영한 V1 대시보드입니다.
* **1. 결측치 우회(Dual-Ensemble)**: M2000 데이터를 과거 10년 치나 억지로 백캐스팅하지 않고, M1980 전용(Global)과 최근 데이터 전용(Local) 모델을 분리 학습한 후 가중 평균(0.4:0.6)하여 시계열 편향을 차단했습니다.
* **2. 수익률 곡선(Yield Curve)**: 단기-장기 간의 기간 구조 스프레드와 곡률(Convexity) 지표를 투입했습니다.
* **3. 유동성 충격(Liquidity Shock)**: 단순 변동성이 아닌 '변동성의 가속도'와 은닉 마르코프 모델(HMM)로 도출한 '위기 국면 확률'을 XGBoost 피처로 삽입하여 유동성 발작(Margin Call)에 모델이 방어적으로 대응하도록 설계했습니다.

아래 슬라이더를 통해 과거 1997 IMF, 2008 금융위기, 2020 코로나 사태부터 **미래 구간(2027년 5월)**까지 듀얼 모델의 결과를 확인해 보세요!
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(md),
    nbf.v4.new_code_cell(code)
]

with open('USDKRW_V1_Dashboard.ipynb', 'w') as f:
    nbf.write(nb, f)
print("Notebook generated: USDKRW_V1_Dashboard.ipynb")
