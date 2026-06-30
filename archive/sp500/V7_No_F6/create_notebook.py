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

def create_dashboard():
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
            sub_df = df_full[(df_full['Date'] >= start_date) & (df_full['Date'] <= end_date)]
            ax.plot(sub_df['Date'], sub_df['SP500_Close'], color='black', linewidth=1.5, label='S&P 500')
            ax.plot(sub_df['Date'], sub_df['KAMA_10'], color='orange', linestyle='--', linewidth=1.5, label='KAMA')
            
            for i in range(len(sub_df) - 1):
                x1, x2 = sub_df['Date'].iloc[i], sub_df['Date'].iloc[i+1]
                sig = sub_df[signal_col].iloc[i]
                if pd.isna(sig): continue
                is_up = sig == 1
                is_future = pd.isna(sub_df['Target_KAMA'].iloc[i])
                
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
            ax.set_xlim(start_date, end_date) # CRITICAL: Forces axis to show future dates
            
        # 3. Initial Version Regime
        plot_regime(ax3, df_init, 'Meta_Signal', 'V5 INITIAL (Defensive) - Regime Map')
        
        # 4. Advanced Version Regime
        plot_regime(ax4, df_adv, 'Meta_Signal', 'V5 ADVANCED (PDF Guided) - Regime Map')
        
        # 5. V6 Super Ensemble Regime
        plot_regime(ax5, df_super, 'Super_Meta_Signal', 'V6 SUPER ENSEMBLE (Dynamic Toggling) - Regime Map')
        
        plt.tight_layout()
        plt.show()

    out = widgets.interactive_output(plot_comparison, {'start_date': date_range_slider, 'end_date': date_range_slider})
    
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

if __name__ == '__main__':
    # This is meant to run inside Jupyter
    pass
