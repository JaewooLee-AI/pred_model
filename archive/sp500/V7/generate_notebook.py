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

df_init['Date'] = pd.to_datetime(df_init['Date'])
df_adv['Date'] = pd.to_datetime(df_adv['Date'])
df_super['Date'] = pd.to_datetime(df_super['Date'])

print(f"Loaded Initial Version: {len(df_init)} rows")
print(f"Loaded Advanced Version: {len(df_adv)} rows")
print(f"Loaded V6 Super Ensemble: {len(df_super)} rows")

def prep_backtest(df):
    df['Weekly_Return'] = df['SP500_Close'].pct_change()
    df['Strategy_Return'] = df['Weekly_Return'] * df['Meta_Signal'].shift(1)
    backtest_df = df.dropna(subset=['Strategy_Return']).copy()
    backtest_df['BnH_Cum_Return'] = (1 + backtest_df['Weekly_Return']).cumprod()
    backtest_df['Strategy_Cum_Return'] = (1 + backtest_df['Strategy_Return']).cumprod()
    return backtest_df

bt_init = prep_backtest(df_init)
bt_adv = prep_backtest(df_adv)

def prep_backtest_super(df):
    df['Weekly_Return'] = df['SP500_Close'].pct_change()
    df['Strategy_Return'] = df['Weekly_Return'] * df['Super_Meta_Signal'].shift(1)
    backtest_df = df.dropna(subset=['Strategy_Return']).copy()
    backtest_df['BnH_Cum_Return'] = (1 + backtest_df['Weekly_Return']).cumprod()
    backtest_df['Strategy_Cum_Return'] = (1 + backtest_df['Strategy_Return']).cumprod()
    return backtest_df

bt_super = prep_backtest_super(df_super)

min_date = bt_init['Date'].min().date()
max_date = df_init['Date'].max().date()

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
    sub_bt_adv['Strat_Cum'] = (1 + sub_bt_adv['Strategy_Return']).cumprod()
    sub_bt_super['Strat_Cum'] = (1 + sub_bt_super['Strategy_Return']).cumprod()
    
    _, bnh_dd = calculate_mdd(sub_bt_init['BnH_Cum'])
    _, init_dd = calculate_mdd(sub_bt_init['Strat_Cum'])
    _, adv_dd = calculate_mdd(sub_bt_adv['Strat_Cum'])
    _, super_dd = calculate_mdd(sub_bt_super['Strat_Cum'])
    
    fig, (ax1, ax2, ax3, ax4, ax5) = plt.subplots(5, 1, figsize=(16, 26), gridspec_kw={'height_ratios': [2, 1, 1.2, 1.2, 1.2]})
    
    # 1. Cumulative Returns
    ax1.plot(sub_bt_init['Date'], sub_bt_init['BnH_Cum'], label='S&P 500 (Buy & Hold)', color='gray', alpha=0.7)
    ax1.plot(sub_bt_init['Date'], sub_bt_init['Strat_Cum'], label='V5 Initial (Defensive)', color='blue', linestyle='--', linewidth=2)
    ax1.plot(sub_bt_adv['Date'], sub_bt_adv['Strat_Cum'], label='V5 Advanced (PDF Guided)', color='purple', linestyle='-.', linewidth=2)
    ax1.plot(sub_bt_super['Date'], sub_bt_super['Strat_Cum'], label='V6 Super Ensemble', color='red', linewidth=3)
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
    ax2.set_title('Drawdown (%) Comparison')
    ax2.set_ylabel('% Drawdown')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(start_date, end_date)
    
    # Helper for regime plots
    def plot_regime(ax, df_full, signal_col, title):
        sub_df = df_full[(df_full['Date'] >= start_date) & (df_full['Date'] <= end_date)].copy()
        
        # Determine the probability column matching this signal column to ffill it
        prob_col = 'Super_Prob' if 'Super' in signal_col else ('Prob_Advanced' if 'Advanced' in signal_col else 'Prob_Initial')
        if prob_col in sub_df.columns:
            sub_df[prob_col] = sub_df[prob_col].ffill()
            sub_df[signal_col] = sub_df[prob_col].apply(lambda x: 1.0 if x >= 0.5 else (0.0 if pd.notna(x) else np.nan))
            
        ax.plot(sub_df['Date'], sub_df['SP500_Close'], color='black', linewidth=1.5, label='S&P 500')
        ax.plot(sub_df['Date'], sub_df['KAMA_10'], color='orange', linestyle='--', linewidth=1.5, label='KAMA')
        
        for i in range(len(sub_df) - 1):
            x1, x2 = sub_df['Date'].iloc[i], sub_df['Date'].iloc[i+1]
            sig = sub_df[signal_col].iloc[i]
            if pd.isna(sig): continue
            is_up = sig == 1.0
            is_future = pd.isna(sub_df['Target_KAMA'].iloc[i]) if 'Target_KAMA' in sub_df.columns else False
            
            color = 'lightgreen' if is_up else 'lightcoral'
            alpha = 0.4 if is_up else 0.5
            hatch = '////' if is_future else 'none'
            ax.axvspan(x1, x2, color=color, alpha=alpha, hatch=hatch, edgecolor='none')
            
        green_patch = Patch(color='lightgreen', alpha=0.4, label='Predicted Bull (Invest)')
        red_patch = Patch(color='lightcoral', alpha=0.5, label='Predicted Bear (Cash)')
        future_patch = Patch(facecolor='white', hatch='////', edgecolor='black', label='Future Unknown Data')
        handles, labels = ax.get_legend_handles_labels()
        handles.extend([green_patch, red_patch, future_patch])
        ax.legend(handles=handles)
        ax.set_title(title)
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        ax.set_xlim(start_date, end_date)
        
    # 3. Initial Version Regime
    plot_regime(ax3, df_init, 'Meta_Signal', 'V5 INITIAL (Defensive) - Regime Map')
    
    # 4. Advanced Version Regime
    plot_regime(ax4, df_adv, 'Meta_Signal', 'V5 ADVANCED (PDF Guided) - Regime Map')
    
    # 5. V6 Super Ensemble Regime
    plot_regime(ax5, df_super, 'Super_Meta_Signal', 'V6 SUPER ENSEMBLE (Dynamic Toggling) - Regime Map')
    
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

md = """# 🚀 S&P 500 V6 Super Ensemble 대시보드

### 📌 향후 모델 데이터(SP500.csv 등) 업데이트 후 실행 절차
새로운 시장 데이터가 추가되었을 경우, 다음 절차를 따라 모델을 갱신하세요.
1. 터미널(Terminal)에서 `V5/` 폴더로 이동합니다.
2. `sh update_all_sp500.sh` 명령어를 실행합니다. (이 스크립트는 내부적으로 초기 방어형 -> 고도화 공격형 -> 최종 V6 Super Ensemble 융합 기계학습까지 모든 절차를 순서대로 자동 실행합니다.)
3. 명령어 실행이 완료된 후, 이 쥬피터 노트북 파일을 여시고 맨 위부터 **전체 셀 실행(Run All)** 을 해주시면 됩니다.

---

* **V5 Initial (방어형)**: `scale_pos_weight`가 강하게 들어가 하락장을 완벽히 피하지만 상승장에서 늦습니다.
* **V5 Advanced (공격형)**: PDF 논문 기반의 고급 피처를 추가하여 2023-2024년 상승장을 온전히 추종합니다.
* **V6 Super Ensemble**: 3번째 차트에서 질문하신 바로 그 모델입니다. 이 모델은 **VOL4_F6 (변동성) 수치 뿐만 아니라, 1. 변동성의 Z-Score(비정상 수준), 2. HMM(은닉마르코프) 체제 확률, 3. 방어형 확률, 4. 공격형 확률**을 모두 머신러닝(Logistic Regression)에 넣어서 AI가 스스로 학습하고 혼합한 최종 아키텍처입니다!

아래 슬라이더를 조절하여 과거부터 **미래 구간(2027년 5월)까지** 3개 모델의 체제 판단을 비교해 보세요!
*(미래 구간은 빗금 무늬로 표시됩니다)*
"""

code_csv = """
# CSV 병합 및 파일 추출
df_export = df_super[['Date', 'SP500_Close', 'KAMA_10', 'Super_Prob', 'Super_Meta_Signal']].copy()
df_export.rename(columns={'Super_Prob': 'V6_Super_Prob', 'Super_Meta_Signal': 'V6_Super_Signal'}, inplace=True)

df_export = pd.merge(df_export, df_init[['Date', 'Meta_Prob', 'Meta_Signal']].rename(columns={'Meta_Prob': 'Prob_Initial', 'Meta_Signal': 'Initial_Signal'}), on='Date', how='left')
df_export = pd.merge(df_export, df_adv[['Date', 'Meta_Prob', 'Meta_Signal']].rename(columns={'Meta_Prob': 'Prob_Advanced', 'Meta_Signal': 'Advanced_Signal'}), on='Date', how='left')

# 정렬 및 저장
df_export = df_export[['Date', 'SP500_Close', 'KAMA_10', 'Prob_Initial', 'Initial_Signal', 'Prob_Advanced', 'Advanced_Signal', 'V6_Super_Prob', 'V6_Super_Signal']]
df_export.to_csv('outputs/SP500_V6_Comparison_Export.csv', index=False)
print("성공적으로 CSV 파일이 추출되었습니다: outputs/SP500_V6_Comparison_Export.csv")
df_export.tail()
"""

nb['cells'] = [
    nbf.v4.new_markdown_cell(md),
    nbf.v4.new_code_cell(code),
    nbf.v4.new_markdown_cell("### 💾 데이터 추출 (CSV Export)\n아래 셀을 실행하시면 세 가지 모델의 확률값과 시그널을 담은 CSV 파일이 저장됩니다."),
    nbf.v4.new_code_cell(code_csv)
]

with open('S&P500_V5_Dual_Model_Viewer.ipynb', 'w') as f:
    nbf.write(nb, f)
print("Notebook updated!")
