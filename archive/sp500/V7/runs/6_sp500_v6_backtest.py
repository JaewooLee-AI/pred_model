import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

def calculate_mdd(cum_returns):
    rolling_max = cum_returns.cummax()
    drawdown = cum_returns / rolling_max - 1
    mdd = drawdown.min()
    return mdd, drawdown

def run_backtest():
    print("Loading V6 Super Ensemble Predictions...")
    df = pd.read_csv('../outputs/SP500_V6_Super_Ensemble.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Calculate returns
    df['Weekly_Return'] = df['SP500_Close'].pct_change()
    
    # Strategy Returns (shift signal by 1)
    df['Init_Signal_Shift'] = (df['Prob_Initial'] >= 0.5).astype(int).shift(1)
    df['Adv_Signal_Shift'] = (df['Prob_Advanced'] >= 0.5).astype(int).shift(1)
    df['Super_Signal_Shift'] = df['Super_Meta_Signal'].shift(1)
    
    df['Strategy_Init'] = df['Weekly_Return'] * df['Init_Signal_Shift']
    df['Strategy_Adv'] = df['Weekly_Return'] * df['Adv_Signal_Shift']
    df['Strategy_Super'] = df['Weekly_Return'] * df['Super_Signal_Shift']
    
    backtest_df = df.dropna(subset=['Strategy_Init', 'Strategy_Adv', 'Strategy_Super']).copy()
    
    # Cumulative Returns
    backtest_df['BnH_Cum'] = (1 + backtest_df['Weekly_Return']).cumprod()
    backtest_df['Init_Cum'] = (1 + backtest_df['Strategy_Init']).cumprod()
    backtest_df['Adv_Cum'] = (1 + backtest_df['Strategy_Adv']).cumprod()
    backtest_df['Super_Cum'] = (1 + backtest_df['Strategy_Super']).cumprod()
    
    # MDD
    bnh_mdd, bnh_dd = calculate_mdd(backtest_df['BnH_Cum'])
    init_mdd, init_dd = calculate_mdd(backtest_df['Init_Cum'])
    adv_mdd, adv_dd = calculate_mdd(backtest_df['Adv_Cum'])
    super_mdd, super_dd = calculate_mdd(backtest_df['Super_Cum'])
    
    # CAGR
    years = (backtest_df['Date'].max() - backtest_df['Date'].min()).days / 365.25
    bnh_cagr = (backtest_df['BnH_Cum'].iloc[-1] ** (1 / years)) - 1
    init_cagr = (backtest_df['Init_Cum'].iloc[-1] ** (1 / years)) - 1
    adv_cagr = (backtest_df['Adv_Cum'].iloc[-1] ** (1 / years)) - 1
    super_cagr = (backtest_df['Super_Cum'].iloc[-1] ** (1 / years)) - 1
    
    print(f"Evaluated Backtest Period: {backtest_df['Date'].min().date()} to {backtest_df['Date'].max().date()}")
    print(f"\\n--- V6 Super Ensemble Performance Results ---")
    print(f"Period: {years:.1f} Years")
    print(f"[Buy & Hold]      CAGR: {bnh_cagr*100:.2f}%, MDD: {bnh_mdd*100:.2f}%, Total: {(backtest_df['BnH_Cum'].iloc[-1]-1)*100:.2f}%")
    print(f"[V5 Initial]      CAGR: {init_cagr*100:.2f}%, MDD: {init_mdd*100:.2f}%, Total: {(backtest_df['Init_Cum'].iloc[-1]-1)*100:.2f}%")
    print(f"[V5 Advanced]     CAGR: {adv_cagr*100:.2f}%, MDD: {adv_mdd*100:.2f}%, Total: {(backtest_df['Adv_Cum'].iloc[-1]-1)*100:.2f}%")
    print(f"[V6 Super Stacking] CAGR: {super_cagr*100:.2f}%, MDD: {super_mdd*100:.2f}%, Total: {(backtest_df['Super_Cum'].iloc[-1]-1)*100:.2f}%")
    
    # Plotting
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(16, 21), gridspec_kw={'height_ratios': [2, 1, 1.5]})
    
    ax1.plot(backtest_df['Date'], backtest_df['BnH_Cum'], label='S&P 500 (Buy & Hold)', color='gray', alpha=0.5)
    ax1.plot(backtest_df['Date'], backtest_df['Init_Cum'], label='V5 Initial (Defensive)', color='blue', linestyle='--', linewidth=1.5, alpha=0.7)
    ax1.plot(backtest_df['Date'], backtest_df['Adv_Cum'], label='V5 Advanced (PDF Guided)', color='purple', linestyle='-.', linewidth=1.5, alpha=0.7)
    ax1.plot(backtest_df['Date'], backtest_df['Super_Cum'], label='V6 Super Ensemble (Dynamic Toggling)', color='red', linewidth=3)
    ax1.set_yscale('log')
    ax1.set_title('V6 Super Ensemble vs V5 Initial vs V5 Advanced (Log Scale)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.fill_between(backtest_df['Date'], bnh_dd * 100, 0, color='gray', alpha=0.3, label='S&P 500 Drawdown')
    ax2.plot(backtest_df['Date'], super_dd * 100, color='red', linewidth=2, label='V6 Super Drawdown')
    ax2.set_title('Drawdown (%)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    ax3.plot(df['Date'], df['SP500_Close'], color='black', linewidth=1.5, label='S&P 500')
    ax3.plot(df['Date'], df['KAMA_10'], color='orange', linestyle='--', linewidth=1.5, label='KAMA')
    
    for i in range(len(df) - 1):
        x1 = df['Date'].iloc[i]
        x2 = df['Date'].iloc[i+1]
        
        sig = df['Super_Meta_Signal'].iloc[i]
        if pd.isna(sig): continue
            
        is_up = sig == 1
        
        # Check if future
        is_future = pd.isna(df['Target_KAMA'].iloc[i])
        
        color = 'lightgreen' if is_up else 'lightcoral'
        alpha = 0.4 if is_up else 0.5
        hatch = '////' if is_future else 'none'
        
        ax3.axvspan(x1, x2, color=color, alpha=alpha, hatch=hatch, edgecolor='none')
        
    # Add dummy proxy artists for legend
    from matplotlib.patches import Patch
    green_patch = Patch(color='lightgreen', alpha=0.4, label='V6 Predicted Bull (Invest)')
    red_patch = Patch(color='lightcoral', alpha=0.5, label='V6 Predicted Bear (Cash)')
    future_patch = Patch(facecolor='white', hatch='////', edgecolor='black', label='Future Unknown Data')
    handles, labels = ax3.get_legend_handles_labels()
    handles.extend([green_patch, red_patch, future_patch])
    ax3.legend(handles=handles)
        
    ax3.set_title('V6 Super Ensemble Regime Map (Green = Invest, Red = Cash)')
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../outputs/SP500_V6_Super_Result.png', dpi=300, bbox_inches='tight')
    print("Saved V6 final chart to ../outputs/SP500_V6_Super_Result.png")

if __name__ == '__main__':
    run_backtest()
