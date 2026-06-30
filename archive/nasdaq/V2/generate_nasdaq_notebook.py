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

df_init = pd.read_csv('outputs/NASDAQ_V2_Initial_Ensemble.csv')
df_adv = pd.read_csv('outputs/NASDAQ_V2_Advanced_Ensemble.csv')
df_super = pd.read_csv('outputs/NASDAQ_V2_Final_Export.csv')

df_init['Date'] = pd.to_datetime(df_init['Date'])
df_adv['Date'] = pd.to_datetime(df_adv['Date'])
df_super['Date'] = pd.to_datetime(df_super['Date'])

if 'KAMA_10' in df_init.columns:
    df_adv = df_adv.merge(df_init[['Date', 'KAMA_10']], on='Date', how='left')
    df_super = df_super.merge(df_init[['Date', 'KAMA_10']], on='Date', how='left')

def prep_backtest(df, signal_col):
    df = df.copy()
    df['Weekly_Return'] = df['NASDAQ_Close'].pct_change()
    df['Strategy_Return'] = df['Weekly_Return'] * df[signal_col].shift(1)
    backtest_df = df.dropna(subset=['Strategy_Return']).copy()
    backtest_df['BnH_Cum_Return'] = (1 + backtest_df['Weekly_Return']).cumprod()
    backtest_df['Strategy_Cum_Return'] = (1 + backtest_df['Strategy_Return']).cumprod()
    return backtest_df

bt_init = prep_backtest(df_init, 'Meta_Signal')
bt_adv = prep_backtest(df_adv, 'Advanced_Signal')
bt_super = prep_backtest(df_super, 'Super_Signal')

def plot_comparison(start_date, end_date):
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)
    
    sub_bt_init = bt_init[(bt_init['Date'] >= start_date) & (bt_init['Date'] <= end_date)].copy()
    sub_bt_adv = bt_adv[(bt_adv['Date'] >= start_date) & (bt_adv['Date'] <= end_date)].copy()
    sub_bt_super = bt_super[(bt_super['Date'] >= start_date) & (bt_super['Date'] <= end_date)].copy()
    
    if len(sub_bt_init) < 5:
        print("선택한 구간의 데이터가 너무 적습니다.")
        return
        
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
    
    fig, (ax1, ax2, ax3, ax4, ax5, ax6) = plt.subplots(6, 1, figsize=(15, 20), gridspec_kw={'height_ratios': [2, 1, 1, 1, 1, 1]})
    
    # 1. Cumulative Returns
    ax1.plot(sub_bt_init['Date'], sub_bt_init['BnH_Cum'], label='NASDAQ (Buy & Hold)', color='gray', alpha=0.7)
    ax1.plot(sub_bt_init['Date'], sub_bt_init['Strat_Cum'], label='Track A (Defensive Macro)', color='blue', linestyle='--', linewidth=2)
    if len(sub_bt_adv) > 0:
        ax1.plot(sub_bt_adv['Date'], sub_bt_adv['Strat_Cum'], label='Track A+B (Advanced Blend)', color='purple', linestyle='-.', linewidth=2)
    if len(sub_bt_super) > 0:
        ax1.plot(sub_bt_super['Date'], sub_bt_super['Strat_Cum'], label='V2 Super Ensemble (Downside-Vol Fallback)', color='green', linewidth=4)
    ax1.set_yscale('log')
    ax1.set_title(f'Cumulative Return Comparison (Log Scale) | {start_date.date()} ~ {end_date.date()}')
    ax1.set_ylabel('Growth of $1')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(start_date, end_date)
    
    # 2. Drawdowns
    ax2.fill_between(sub_bt_init['Date'], bnh_dd * 100, 0, color='gray', alpha=0.3, label='NASDAQ Drawdown')
    ax2.plot(sub_bt_init['Date'], init_dd * 100, color='blue', linestyle='--', linewidth=1.5, label='Track A Drawdown')
    if len(sub_bt_adv) > 0:
        ax2.plot(sub_bt_adv['Date'], adv_dd * 100, color='purple', linestyle='-.', linewidth=1.5, label='Track A+B Drawdown')
    if len(sub_bt_super) > 0:
        ax2.plot(sub_bt_super['Date'], super_dd * 100, color='green', linewidth=2.5, label='V2 Super Ensemble Drawdown')
    ax2.set_title('Drawdown (%) Comparison')
    ax2.set_ylabel('% Drawdown')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(start_date, end_date)
    
    def plot_regime(ax, df_full, signal_col, title):
        sub_df = df_full[(df_full['Date'] >= start_date) & (df_full['Date'] <= end_date)].copy()
        if len(sub_df) == 0: return
        
        ax.plot(sub_df['Date'], sub_df['NASDAQ_Close'], color='black', linewidth=1.5, label='NASDAQ')
        if 'KAMA_10' in sub_df.columns:
            ax.plot(sub_df['Date'], sub_df['KAMA_10'], color='orange', linestyle='--', linewidth=1.5, label='KAMA')
        
        # Fill missing signals with previous value for continuous plotting
        sub_df[signal_col] = sub_df[signal_col].ffill()
        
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
        
        # Remove duplicate labels
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys())
        
        ax.set_title(title)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(start_date, end_date)
        
    plot_regime(ax3, df_init, 'Meta_Signal', 'Track A (Defensive Macro) - Regime Map')
    if len(df_adv) > 0:
        plot_regime(ax4, df_adv, 'Advanced_Signal', 'Track A+B (Blend) - Regime Map')
    if len(df_super) > 0:
        plot_regime(ax5, df_super, 'Super_Signal', 'V2 Super Ensemble (Downside-Vol / Smoothed HMM) - Regime Map')
    
    # 6. Smoothed HMM State Probabilities
    sub_hmm = df_super[(df_super['Date'] >= start_date) & (df_super['Date'] <= end_date)].copy()
    if len(sub_hmm) > 0 and 'HMM_HyperRally_Prob' in sub_hmm.columns:
        ax6.plot(sub_hmm['Date'], sub_hmm['HMM_Bull_Prob'], label='Bull State Prob', color='green', alpha=0.7)
        ax6.plot(sub_hmm['Date'], sub_hmm['HMM_Bear_Prob'], label='Bear/Panic State Prob', color='red', alpha=0.7)
        ax6.plot(sub_hmm['Date'], sub_hmm['HMM_Consolidation_Prob'], label='Consolidation Prob', color='orange', alpha=0.7)
        ax6.plot(sub_hmm['Date'], sub_hmm['HMM_HyperRally_Prob'], label='Hyper-Rally Prob', color='purple', alpha=0.9, linewidth=2)
        ax6.set_title('Smoothed 4-State HMM Regime Probabilities (Median Filtered)')
        ax6.legend()
        ax6.grid(True, alpha=0.3)
        ax6.set_xlim(start_date, end_date)
    
    plt.tight_layout()
    plt.show()

date_range_slider = widgets.SelectionRangeSlider(
    options=[d.date() for d in df_init['Date']],
    index=(0, len(df_init)-1),
    description='기간 선택',
    layout={'width': '800px'}
)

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

    md = """# 🚀 NASDAQ V2 고도화 모델 대시보드 (Downside Fallback)

### 📌 향후 모델 업데이트 후 실행 절차
새로운 시장 데이터가 추가되었을 경우, 다음 절차를 따르세요.
1. 터미널(Terminal)에서 `NASDAQ/V2/` 폴더로 이동합니다.
2. `sh update_all_nasdaq.sh` 명령어를 실행합니다. 
3. 명령어 실행이 완료된 후, 이 노트북 파일을 열고 **전체 셀 실행(Run All)** 을 누릅니다.

---

### 🛡️ NASDAQ V2 아키텍처 업그레이드 포인트
* **HMM Median Filtering**: 기존 V1에서 상태가 너무 자주 바뀌던 Whipsaw 현상을 1D Median 필터로 깎아내어 굵직한 체제 전환만 포착합니다.
* **Downside Volatility Fallback**: 건전한 랠리로 인한 상승 변동성이 아닌, 오직 **패닉 셀링에 의한 하락 변동성(Downside Z-score > 2.0)** 에만 방어 모드(Track A)를 강제 가동합니다.
* **KAMA Whipsaw 회피**: Fast EMA를 4일로 늦춰 단기 노이즈에 털리지 않고 묵묵히 트렌드를 추종합니다.
* 하단 슬라이더를 통해 V1 대비 얼마나 불필요한 현금화가 줄어들고 상승 추세를 잘 타는지 비교해 보세요!
"""

    nb['cells'] = [
        nbf.v4.new_markdown_cell(md),
        nbf.v4.new_code_cell(code)
    ]
    
    out_file = "NASDAQ_V2_Viewer.ipynb"
    with open(out_file, 'w', encoding='utf-8') as f:
        nbf.write(nb, f)
    print(f"Generated {out_file} successfully.")

if __name__ == '__main__':
    create_notebook()
