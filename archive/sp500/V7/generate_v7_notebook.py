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

def calculate_mdd(cum_returns):
    rolling_max = cum_returns.cummax()
    drawdown = cum_returns / rolling_max - 1
    mdd = drawdown.min()
    return mdd, drawdown

print("데이터를 불러오고 처리하는 중입니다. 잠시만 기다려주세요...")

# 데이터 로드
df_init = pd.read_csv('outputs/SP500_V5_Initial_Ensemble.csv')
df_adv = pd.read_csv('outputs/SP500_V5_Advanced_Ensemble.csv')
df_super = pd.read_csv('outputs/SP500_V6_Super_Ensemble.csv')
df_meta = pd.read_csv('outputs/SP500_V7_Meta_Labeling.csv')

df_init['Date'] = pd.to_datetime(df_init['Date'])
df_adv['Date'] = pd.to_datetime(df_adv['Date'])
df_super['Date'] = pd.to_datetime(df_super['Date'])
df_meta['Date'] = pd.to_datetime(df_meta['Date'])

print(f"Loaded Initial Version: {len(df_init)} rows")
print(f"Loaded Advanced Version: {len(df_adv)} rows")
print(f"Loaded V6 Super Ensemble: {len(df_super)} rows")
print(f"Loaded V7 Meta Labeling: {len(df_meta)} rows")

def prep_backtest(df, signal_col):
    df = df.copy()
    df['Weekly_Return'] = df['SP500_Close'].pct_change()
    df['Strategy_Return'] = df['Weekly_Return'] * df[signal_col].shift(1)
    backtest_df = df.dropna(subset=['Strategy_Return']).copy()
    backtest_df['BnH_Cum_Return'] = (1 + backtest_df['Weekly_Return']).cumprod()
    backtest_df['Strategy_Cum_Return'] = (1 + backtest_df['Strategy_Return']).cumprod()
    return backtest_df

bt_init = prep_backtest(df_init, 'Meta_Signal')
bt_adv = prep_backtest(df_adv, 'Meta_Signal')
bt_super = prep_backtest(df_super, 'Super_Meta_Signal')
bt_meta = prep_backtest(df_meta, 'V7_Signal')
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
    sub_bt_meta = bt_meta[(bt_meta['Date'] >= start_date) & (bt_meta['Date'] <= end_date)].copy()
    
    if len(sub_bt_init) < 5:
        print("선택한 구간의 데이터가 너무 적습니다.")
        return
        
    # Recalculate cum returns for the slice
    sub_bt_init['BnH_Cum'] = (1 + sub_bt_init['Weekly_Return']).cumprod()
    sub_bt_init['Strat_Cum'] = (1 + sub_bt_init['Strategy_Return']).cumprod()
    sub_bt_adv['Strat_Cum'] = (1 + sub_bt_adv['Strategy_Return']).cumprod()
    sub_bt_super['Strat_Cum'] = (1 + sub_bt_super['Strategy_Return']).cumprod()
    sub_bt_meta['Strat_Cum'] = (1 + sub_bt_meta['Strategy_Return']).cumprod()
    
    _, bnh_dd = calculate_mdd(sub_bt_init['BnH_Cum'])
    _, init_dd = calculate_mdd(sub_bt_init['Strat_Cum'])
    _, adv_dd = calculate_mdd(sub_bt_adv['Strat_Cum'])
    _, super_dd = calculate_mdd(sub_bt_super['Strat_Cum'])
    _, meta_dd = calculate_mdd(sub_bt_meta['Strat_Cum'])
    
    fig, (ax1, ax2, ax3, ax4, ax5, ax6) = plt.subplots(6, 1, figsize=(16, 20), gridspec_kw={'height_ratios': [2, 1, 1, 1, 1, 1.2]})
    
    # 1. Cumulative Returns
    ax1.plot(sub_bt_init['Date'], sub_bt_init['BnH_Cum'], label='S&P 500 (Buy & Hold)', color='gray', alpha=0.7)
    ax1.plot(sub_bt_init['Date'], sub_bt_init['Strat_Cum'], label='V5 Initial (Defensive)', color='blue', linestyle='--', linewidth=2)
    ax1.plot(sub_bt_adv['Date'], sub_bt_adv['Strat_Cum'], label='V5 Advanced (PDF Guided)', color='purple', linestyle='-.', linewidth=2)
    ax1.plot(sub_bt_super['Date'], sub_bt_super['Strat_Cum'], label='V6 Super Ensemble', color='red', linewidth=3)
    ax1.plot(sub_bt_meta['Date'], sub_bt_meta['Strat_Cum'], label='V7 Triple-Barrier Meta', color='green', linewidth=4)
    ax1.set_yscale('log')
    ax1.set_title(f'Cumulative Return Comparison (Log Scale) | {start_date.date()} ~ {end_date.date()}')
    ax1.set_ylabel('Growth of $1')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(start_date, end_date)
    
    # 2. Drawdowns
    ax2.fill_between(sub_bt_init['Date'], bnh_dd * 100, 0, color='gray', alpha=0.3, label='S&P 500 Drawdown')
    ax2.plot(sub_bt_init['Date'], init_dd * 100, color='blue', linestyle='--', linewidth=1.5, label='Initial Drawdown')
    ax2.plot(sub_bt_adv['Date'], adv_dd * 100, color='purple', linestyle='-.', linewidth=1.5, label='Advanced Drawdown')
    ax2.plot(sub_bt_super['Date'], super_dd * 100, color='red', linewidth=2, label='V6 Super Drawdown')
    ax2.plot(sub_bt_meta['Date'], meta_dd * 100, color='green', linewidth=2.5, label='V7 Meta Drawdown')
    ax2.set_title('Drawdown (%) Comparison')
    ax2.set_ylabel('% Drawdown')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(start_date, end_date)
    
    # Helper for regime plots
    def plot_regime(ax, df_full, signal_col, title):
        sub_df = df_full[(df_full['Date'] >= start_date) & (df_full['Date'] <= end_date)].copy()
        
        prob_col = 'V7_Bet_Size' if 'V7' in signal_col else ('Super_Prob' if 'Super' in signal_col else ('Prob_Advanced' if 'Advanced' in signal_col else 'Prob_Initial'))
        if prob_col in sub_df.columns:
            sub_df[prob_col] = sub_df[prob_col].ffill()
            sub_df[signal_col] = sub_df[signal_col].ffill()
            
        ax.plot(sub_df['Date'], sub_df['SP500_Close'], color='black', linewidth=1.5, label='S&P 500')
        ax.plot(sub_df['Date'], sub_df['KAMA_10'], color='orange', linestyle='--', linewidth=1.5, label='KAMA')
        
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
        red_patch = Patch(color='lightcoral', alpha=0.5, label='Predicted Bear (Cash)')
        handles, labels = ax.get_legend_handles_labels()
        handles.extend([green_patch, red_patch])
        ax.legend(handles=handles)
        ax.set_title(title)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(start_date, end_date)
        
    # 3. Initial
    plot_regime(ax3, df_init, 'Meta_Signal', 'V5 INITIAL (Defensive) - Regime Map')
    
    # 4. Advanced
    plot_regime(ax4, df_adv, 'Meta_Signal', 'V5 ADVANCED (PDF Guided) - Regime Map')
    
    # 5. V6 Super Ensemble
    plot_regime(ax5, df_super, 'Super_Meta_Signal', 'V6 SUPER ENSEMBLE (Dynamic Toggling) - Regime Map')
    
    # 6. V7 Triple-Barrier Meta
    plot_regime(ax6, df_meta, 'V7_Signal', 'V7 TRIPLE-BARRIER META (Filtered Bet Sizing) - Regime Map')
    
    plt.tight_layout()
    plt.show()

def update_plot(date_range):
    start, end = date_range
    plot_comparison(start, end)
    
widgets.interact(update_plot, date_range=date_range_slider);
"""

md = """# 🚀 S&P 500 V7 Triple-Barrier Meta-Labeling 대시보드

### 📌 향후 모델 데이터(SP500.csv 등) 업데이트 후 실행 절차
새로운 시장 데이터가 추가되었을 경우, 다음 절차를 따라 모델을 갱신하세요.
1. 터미널(Terminal)에서 `SP500/V7/` 폴더로 이동합니다.
2. `sh update_all_sp500.sh` 명령어를 실행합니다. (초기 방어형 -> 고도화 공격형 -> V6 융합 -> V7 삼중 장벽 베팅사이즈 산출까지 모두 자동 실행됩니다.)
3. 명령어 실행이 완료된 후, 이 쥬피터 노트북 파일을 여시고 맨 위부터 **전체 셀 실행(Run All)** 을 해주시면 됩니다.

---

### 🛡️ V7 삼중 장벽 방법론 (손익비 1.5 : 1.0)
* **V6 Super Ensemble**의 약점(손익비를 고려하지 않은 확률)을 보완하기 위해 2차 메타 라벨링을 적용했습니다.
* **상단 익절선(1.5 * 변동성)** 에 도달할 수 있는지 모델이 스스로 검증합니다.
* V6 확률이 아무리 높아도, V7 베팅 모델이 "손절될 확률이 높다"고 판단하면 진입을 포기(Cash)합니다.
* 초록색 선(V7)의 성과(안정성 및 수익률)가 기존 빨간색 선(V6)보다 얼마나 개선되었는지 아래 슬라이더를 통해 확인하세요!
"""

code_csv = """
# CSV 병합 및 파일 추출
df_export = df_meta[['Date', 'SP500_Close', 'KAMA_10', 'Super_Prob', 'V7_Bet_Size', 'V7_Signal']].copy()
df_export.to_csv('outputs/SP500_V7_Final_Export.csv', index=False)
print("성공적으로 CSV 파일이 추출되었습니다: outputs/SP500_V7_Final_Export.csv")
df_export.tail()
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(md),
    nbf.v4.new_code_cell(code),
    nbf.v4.new_markdown_cell("### 💾 데이터 추출 (CSV Export)\n아래 셀을 실행하시면 세 가지 모델의 확률값과 시그널을 담은 CSV 파일이 저장됩니다."),
    nbf.v4.new_code_cell(code_csv)
]

with open('S&P500_V7_Viewer.ipynb', 'w') as f:
    nbf.write(nb, f)
print("V7 Notebook generated!")
