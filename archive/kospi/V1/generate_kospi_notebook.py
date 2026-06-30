import nbformat as nbf

def create_notebook():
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

def calculate_mdd(cum_returns):
    rolling_max = cum_returns.cummax()
    drawdown = cum_returns / rolling_max - 1
    mdd = drawdown.min()
    return mdd, drawdown

print("데이터를 불러오고 처리하는 중입니다. 잠시만 기다려주세요...")

# 데이터 로드
df_init = pd.read_csv('outputs/KOSPI_V1_Initial_Ensemble.csv')
df_adv = pd.read_csv('outputs/KOSPI_V1_Advanced_Ensemble.csv')
df_super = pd.read_csv('outputs/KOSPI_V1_Final_Export.csv')

df_init['Date'] = pd.to_datetime(df_init['Date'])
df_adv['Date'] = pd.to_datetime(df_adv['Date'])
df_super['Date'] = pd.to_datetime(df_super['Date'])

print(f"Loaded Track A (Initial): {len(df_init)} rows")
print(f"Loaded Track A+B (Advanced): {len(df_adv)} rows")
print(f"Loaded Super Ensemble (Final): {len(df_super)} rows")

def prep_backtest(df, signal_col):
    df = df.copy()
    df['Weekly_Return'] = df['KOSPI_Close'].pct_change()
    df['Strategy_Return'] = df['Weekly_Return'] * df[signal_col].shift(1)
    backtest_df = df.dropna(subset=['Strategy_Return']).copy()
    backtest_df['BnH_Cum_Return'] = (1 + backtest_df['Weekly_Return']).cumprod()
    backtest_df['Strategy_Cum_Return'] = (1 + backtest_df['Strategy_Return']).cumprod()
    return backtest_df

bt_init = prep_backtest(df_init, 'Meta_Signal')
bt_adv = prep_backtest(df_adv, 'Meta_Signal')
bt_super = prep_backtest(df_super, 'Super_Signal')

date_range_slider = widgets.SelectionRangeSlider(
    options=[d.date() for d in df_init['Date']],
    index=(0, len(df_init)-1),
    description='기간 선택',
    layout={'width': '800px'}
)

def plot_comparison(start_date, end_date):
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)
    
    # Slice backtest data
    sub_bt_init = bt_init[(bt_init['Date'] >= start_date) & (bt_init['Date'] <= end_date)].copy()
    sub_bt_adv = bt_adv[(bt_adv['Date'] >= start_date) & (bt_adv['Date'] <= end_date)].copy()
    sub_bt_super = bt_super[(bt_super['Date'] >= start_date) & (bt_super['Date'] <= end_date)].copy()
    
    if len(sub_bt_init) < 5:
        print("선택한 구간의 데이터가 너무 적습니다.")
        return
        
    # Recalculate cum returns for the slice
    sub_bt_init['BnH_Cum'] = (1 + sub_bt_init['Weekly_Return']).cumprod()
    sub_bt_init['Strat_Cum'] = (1 + sub_bt_init['Strategy_Return']).cumprod()
    
    if len(sub_bt_adv) > 0:
        sub_bt_adv['Strat_Cum'] = (1 + sub_bt_adv['Strategy_Return']).cumprod()
    if len(sub_bt_super) > 0:
        sub_bt_super['Strat_Cum'] = (1 + sub_bt_super['Strategy_Return']).cumprod()
    
    _, bnh_dd = calculate_mdd(sub_bt_init['BnH_Cum'])
    _, init_dd = calculate_mdd(sub_bt_init['Strat_Cum'])
    adv_dd = calculate_mdd(sub_bt_adv['Strat_Cum'])[1] if len(sub_bt_adv) > 0 else []
    super_dd = calculate_mdd(sub_bt_super['Strat_Cum'])[1] if len(sub_bt_super) > 0 else []
    
    fig, (ax1, ax2, ax3, ax4, ax5, ax6) = plt.subplots(6, 1, figsize=(16, 32), gridspec_kw={'height_ratios': [2, 1, 1, 1, 1, 1]})
    
    # 1. Cumulative Returns
    ax1.plot(sub_bt_init['Date'], sub_bt_init['BnH_Cum'], label='KOSPI (Buy & Hold)', color='gray', alpha=0.7)
    ax1.plot(sub_bt_init['Date'], sub_bt_init['Strat_Cum'], label='Track A (Defensive, M1980 only)', color='blue', linestyle='--', linewidth=2)
    if len(sub_bt_adv) > 0:
        ax1.plot(sub_bt_adv['Date'], sub_bt_adv['Strat_Cum'], label='Track A+B (Soft-Voting)', color='purple', linestyle='-.', linewidth=2)
    if len(sub_bt_super) > 0:
        ax1.plot(sub_bt_super['Date'], sub_bt_super['Strat_Cum'], label='Super Ensemble (Focal Loss Meta)', color='green', linewidth=4)
    ax1.set_yscale('log')
    ax1.set_title(f'Cumulative Return Comparison (Log Scale) | {start_date.date()} ~ {end_date.date()}')
    ax1.set_ylabel('Growth of $1')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(start_date, end_date)
    
    # 2. Drawdowns
    ax2.fill_between(sub_bt_init['Date'], bnh_dd * 100, 0, color='gray', alpha=0.3, label='KOSPI Drawdown')
    ax2.plot(sub_bt_init['Date'], init_dd * 100, color='blue', linestyle='--', linewidth=1.5, label='Track A Drawdown')
    if len(sub_bt_adv) > 0:
        ax2.plot(sub_bt_adv['Date'], adv_dd * 100, color='purple', linestyle='-.', linewidth=1.5, label='Track A+B Drawdown')
    if len(sub_bt_super) > 0:
        ax2.plot(sub_bt_super['Date'], super_dd * 100, color='green', linewidth=2.5, label='Super Ensemble Drawdown')
    ax2.set_title('Drawdown (%) Comparison')
    ax2.set_ylabel('% Drawdown')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(start_date, end_date)
    
    # Helper for regime plots
    def plot_regime(ax, df_full, signal_col, title):
        sub_df = df_full[(df_full['Date'] >= start_date) & (df_full['Date'] <= end_date)].copy()
        if len(sub_df) == 0: return
        
        prob_col = 'Super_Prob' if 'Super' in signal_col else ('Ensemble_Prob' if 'Ensemble' in df_full.columns else 'Meta_Prob')
        if prob_col in sub_df.columns:
            sub_df[prob_col] = sub_df[prob_col].ffill()
            sub_df[signal_col] = sub_df[signal_col].ffill()
            
        ax.plot(sub_df['Date'], sub_df['KOSPI_Close'], color='black', linewidth=1.5, label='KOSPI')
        
        for i in range(len(sub_df) - 1):
            x1, x2 = sub_df['Date'].iloc[i], sub_df['Date'].iloc[i+1]
            sig = sub_df[signal_col].iloc[i]
            if pd.isna(sig): continue
            is_up = sig == 1.0
            
            color = 'lightgreen' if is_up else 'lightcoral'
            alpha = 0.4 if is_up else 0.5
            hatch = 'none'
            ax.axvspan(x1, x2, color=color, alpha=alpha, hatch=hatch, edgecolor='none')
            
        green_patch = Patch(color='lightgreen', alpha=0.4, label='Predicted Bull (Invest)')
        red_patch = Patch(color='lightcoral', alpha=0.5, label='Predicted Bear/Box (Cash)')
        handles, labels = ax.get_legend_handles_labels()
        handles.extend([green_patch, red_patch])
        ax.legend(handles=handles)
        ax.set_title(title)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(start_date, end_date)
        
    # 3. Track A
    plot_regime(ax3, df_init, 'Meta_Signal', 'Track A (Defensive, M1980 only) - Regime Map')
    
    # 4. Track A+B
    plot_regime(ax4, df_adv, 'Meta_Signal', 'Track A+B (Soft-Voting) - Regime Map')
    
    # 5. Super Ensemble
    plot_regime(ax5, df_super, 'Super_Signal', 'Super Ensemble (Focal Loss Meta Classifier) - Regime Map')
    
    # 6. HMM State Probabilities
    sub_hmm = df_super[(df_super['Date'] >= start_date) & (df_super['Date'] <= end_date)].copy()
    if len(sub_hmm) > 0 and 'HMM_Bull_Prob' in sub_hmm.columns:
        ax6.plot(sub_hmm['Date'], sub_hmm['HMM_Bull_Prob'], label='Bull State Prob', color='green', alpha=0.7)
        ax6.plot(sub_hmm['Date'], sub_hmm['HMM_Bear_Prob'], label='Bear/Panic State Prob', color='red', alpha=0.7)
        ax6.plot(sub_hmm['Date'], sub_hmm['HMM_Box_Prob'], label='Boxpi State Prob', color='orange', alpha=0.7)
        ax6.set_title('3-State HMM Regime Probabilities')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        ax6.set_xlim(start_date, end_date)
    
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

with out:
    plot_comparison(date_range_slider.value[0], date_range_slider.value[1])
"""

    md = """# 🇰🇷 KOSPI V1 맞춤형 기계학습 파이프라인 대시보드

### 📌 향후 모델 데이터(KOSPI.csv 등) 업데이트 후 실행 절차
새로운 시장 데이터가 추가되었을 경우, 다음 절차를 따라 모델을 갱신하세요.
1. 터미널(Terminal)에서 `KOSPI/V1/` 폴더로 이동합니다.
2. `sh update_all_kospi.sh` 명령어를 실행합니다. 
3. 명령어 실행이 완료된 후, 이 쥬피터 노트북 파일을 여시고 맨 위부터 **전체 셀 실행(Run All)** 을 해주시면 됩니다.

---

### 🛡️ KOSPI 5단계 특화 아키텍처 적용 결과
* **Track A (파란 점선)**: M1980 데이터만으로 훈련된 거시적 방어 닻입니다.
* **Track A+B (보라 점선)**: 2007년 이후 M2000 미시구조 피처를 소프트 보팅으로 혼합한 결과입니다.
* **Super Ensemble (초록 실선)**: 3-State HMM 및 초점 손실(Focal Loss)을 장착하여 '박스피'와 '레버리지 휩쏘'를 걸러내는 최종 메타 분류기입니다.
* 하단 슬라이더를 통해 원하시는 구간으로 확대/축소하여 MDD 방어력 및 거래 시그널(초록/빨강 배경)을 상세히 비교해 보세요!
"""

    nb['cells'] = [
        nbf.v4.new_markdown_cell(md),
        nbf.v4.new_code_cell(code)
    ]
    
    out_file = "KOSPI_V1_Viewer.ipynb"
    with open(out_file, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print(f"Generated {out_file} successfully.")

if __name__ == '__main__':
    create_notebook()
