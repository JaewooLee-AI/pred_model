import nbformat as nbf

def generate_notebook():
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

plt.style.use('default')

print("데이터를 불러오고 처리하는 중입니다. 잠시만 기다려주세요...")

# Load V8 Final Output
df = pd.read_csv('outputs/SP500_V8_Final.csv')
df['Date'] = pd.to_datetime(df['Date'])

def calculate_mdd(cum_returns):
    rolling_max = cum_returns.cummax()
    drawdown = cum_returns / rolling_max - 1
    mdd = drawdown.min()
    return mdd, drawdown

df['Weekly_Return'] = df['SP500_Close'].pct_change()
# For backtest, we shift signal by 1
df['Strategy_Return'] = df['Weekly_Return'] * df['V8_Signal'].shift(1)

bt_df = df.dropna(subset=['Strategy_Return']).copy()
bt_df['BnH_Cum'] = (1 + bt_df['Weekly_Return']).cumprod()
bt_df['Strat_Cum'] = (1 + bt_df['Strategy_Return']).cumprod()

date_range_slider = widgets.SelectionRangeSlider(
    options=[d.date() for d in bt_df['Date']],
    index=(0, len(bt_df)-1),
    description='기간 선택',
    layout={'width': '800px'}
)

def plot_dashboard(start_date, end_date):
    start_date = pd.to_datetime(start_date)
    end_date = pd.to_datetime(end_date)
    
    sub_df = bt_df[(bt_df['Date'] >= start_date) & (bt_df['Date'] <= end_date)].copy()
    if len(sub_df) < 5:
        print("데이터가 너무 적습니다.")
        return
        
    sub_df['BnH_Cum'] = (1 + sub_df['Weekly_Return']).cumprod()
    sub_df['Strat_Cum'] = (1 + sub_df['Strategy_Return']).cumprod()
    
    _, bnh_dd = calculate_mdd(sub_df['BnH_Cum'])
    _, strat_dd = calculate_mdd(sub_df['Strat_Cum'])
    
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 14), gridspec_kw={'height_ratios': [2, 1, 1.5]})
    
    # 1. Cumulative Return
    ax1.plot(sub_df['Date'], sub_df['BnH_Cum'], label='S&P 500 (Buy & Hold)', color='gray', alpha=0.7)
    ax1.plot(sub_df['Date'], sub_df['Strat_Cum'], label='V8 Ultimate Meta (Focal Loss & Trend-Scanning)', color='blue', linewidth=3)
    ax1.set_yscale('log')
    ax1.set_title(f'Cumulative Return Comparison (Log Scale) | {start_date.date()} ~ {end_date.date()}', fontsize=14)
    ax1.set_ylabel('Growth of $1')
    ax1.legend()
    ax1.grid(True, linestyle='--', alpha=0.5)
    
    # 2. Drawdowns
    ax2.fill_between(sub_df['Date'], bnh_dd * 100, 0, color='gray', alpha=0.3, label='S&P 500 Drawdown')
    ax2.plot(sub_df['Date'], strat_dd * 100, color='blue', linewidth=2, label='V8 Drawdown')
    ax2.set_title('Drawdown (%) Comparison', fontsize=12)
    ax2.set_ylabel('% Drawdown')
    ax2.legend()
    ax2.grid(True, linestyle='--', alpha=0.5)
    
    # 3. Regime Map
    ax3.plot(sub_df['Date'], sub_df['SP500_Close'], color='black', linewidth=1.5, label='S&P 500 Close (Proxy included)')
    
    for i in range(len(sub_df) - 1):
        x1, x2 = sub_df['Date'].iloc[i], sub_df['Date'].iloc[i+1]
        sig = sub_df['V8_Signal'].iloc[i]
        
        is_future = x1.year >= 2026 and x1.month >= 5 and x1.day >= 29
        hatch_style = '//' if is_future else None
        
        if pd.isna(sig): continue
        is_up = sig == 1.0
        
        color = 'lightgreen' if is_up else 'lightcoral'
        alpha = 0.5
        ax3.axvspan(x1, x2, color=color, alpha=alpha, hatch=hatch_style, edgecolor='none')
        
    green_patch = Patch(color='lightgreen', alpha=0.5, label='Predicted Bull (Invest)')
    red_patch = Patch(color='lightcoral', alpha=0.5, label='Predicted Bear (Cash)')
    future_patch = Patch(facecolor='white', hatch='//', label='Future Proxy Window')
    
    handles, labels = ax3.get_legend_handles_labels()
    handles.extend([green_patch, red_patch, future_patch])
    ax3.legend(handles=handles, loc='upper left')
    ax3.set_title('V8 Regime Map (Trend-Scanning & Custom Focal Loss)', fontsize=12)
    ax3.set_yscale('log')
    ax3.grid(True, linestyle='--', alpha=0.5)
    
    plt.tight_layout()
    plt.show()

def update_plot(date_range):
    start, end = date_range
    plot_dashboard(start, end)
    
widgets.interact(update_plot, date_range=date_range_slider);
"""

    md = """# 🚀 S&P 500 V8 Ultimate Meta-Labeling 대시보드

### 📌 V8 고도화 내역
1. **합성 프록시 종가 (Synthetic Proxy Close)**: 결측된 미래 구간 종가를 V3 방식으로 복원하여 미래 예측 붕괴 현상 완벽 방어.
2. **추세 스캐닝 (Trend-Scanning)**: 다중 윈도우 OLS t-통계량 기반 동적 타겟 라벨링 병합.
3. **Custom Focal Loss 적용**: 극단적 계급 불균형과 희귀한 변곡점 포착을 위해 사용자 정의 XGBoost 비대칭 손실 함수 직접 적용.
"""

    nb['cells'] = [
        nbf.v4.new_markdown_cell(md),
        nbf.v4.new_code_cell(code)
    ]

    with open('../S&P500_V8_Viewer.ipynb', 'w') as f:
        nbf.write(nb, f)
    print("V8 Notebook generated!")

if __name__ == '__main__':
    generate_notebook()
