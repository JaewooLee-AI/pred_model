import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def calculate_mdd(cum_returns):
    rolling_max = cum_returns.cummax()
    drawdown = cum_returns / rolling_max - 1
    mdd = drawdown.min()
    return mdd, drawdown

def run_backtest():
    print("Loading V5 Meta-Ensemble Predictions...")
    df = pd.read_csv('../outputs/SP500_V5_Meta_Ensemble.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Calculate Weekly Returns
    df['Weekly_Return'] = df['SP500_Close'].pct_change()
    
    # Backtest uses the Meta_Signal generated at T-1 to capture return at T
    # Signal=1 -> Invested, Signal=0 -> Cash (0% return)
    # We only backtest where we have both a known Weekly_Return and a previous signal
    df['Strategy_Return'] = df['Weekly_Return'] * df['Meta_Signal'].shift(1)
    
    # Drop rows without strategy return (early rows or future dates where Weekly_Return is NaN)
    backtest_df = df.dropna(subset=['Strategy_Return']).copy()
    
    print(f"Evaluated Backtest Period: {backtest_df['Date'].min().date()} to {backtest_df['Date'].max().date()}")
    
    # Calculate Cumulative Returns
    backtest_df['BnH_Cum_Return'] = (1 + backtest_df['Weekly_Return']).cumprod()
    backtest_df['Strategy_Cum_Return'] = (1 + backtest_df['Strategy_Return']).cumprod()
    
    # Metrics
    years = len(backtest_df) / 52.0
    
    bnh_total_return = backtest_df['BnH_Cum_Return'].iloc[-1] - 1
    bnh_cagr = (1 + bnh_total_return) ** (1/years) - 1
    bnh_mdd, bnh_drawdown = calculate_mdd(backtest_df['BnH_Cum_Return'])
    
    strat_total_return = backtest_df['Strategy_Cum_Return'].iloc[-1] - 1
    strat_cagr = (1 + strat_total_return) ** (1/years) - 1
    strat_mdd, strat_drawdown = calculate_mdd(backtest_df['Strategy_Cum_Return'])
    
    print("\n--- V5 Backtest Performance Results ---")
    print(f"Period: {years:.1f} Years")
    print(f"[Buy & Hold] CAGR: {bnh_cagr*100:.2f}%, MDD: {bnh_mdd*100:.2f}%, Total: {bnh_total_return*100:.2f}%")
    print(f"[V5 AI Meta-Ensemble] CAGR: {strat_cagr*100:.2f}%, MDD: {strat_mdd*100:.2f}%, Total: {strat_total_return*100:.2f}%")
    
    # Plotting
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 16), gridspec_kw={'height_ratios': [3, 1, 1.5]})
    
    # 1. Cumulative Return
    ax1.plot(backtest_df['Date'], backtest_df['BnH_Cum_Return'], label='S&P 500 (Buy & Hold)', color='gray', alpha=0.7)
    ax1.plot(backtest_df['Date'], backtest_df['Strategy_Cum_Return'], label='V5 AI Meta-Ensemble', color='blue', linewidth=2)
    ax1.set_yscale('log')
    ax1.set_title('Cumulative Return (Log Scale)')
    ax1.set_ylabel('Growth of $1')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # 2. Drawdown
    ax2.fill_between(backtest_df['Date'], bnh_drawdown * 100, 0, color='gray', alpha=0.3, label='S&P 500 Drawdown')
    ax2.plot(backtest_df['Date'], strat_drawdown * 100, color='red', linewidth=1.5, label='Strategy Drawdown')
    ax2.set_title('Drawdown (%)')
    ax2.set_ylabel('% Drawdown')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # 3. Market Exposure & KAMA Full Timeline (Including Future)
    # We plot KAMA and colored background for the full timeline
    ax3.plot(df['Date'], df['SP500_Close'], color='black', linewidth=1.5, label='S&P 500 Close')
    ax3.plot(df['Date'], df['KAMA_10'], color='orange', linestyle='--', linewidth=1.5, label='KAMA (Target)')
    
    for i in range(len(df) - 1):
        x1 = df['Date'].iloc[i]
        x2 = df['Date'].iloc[i+1]
        
        # NaN target means future
        is_future = pd.isna(df['Target_KAMA'].iloc[i])
        
        # Meta_Signal could be NaN initially, skip drawing
        if pd.isna(df['Meta_Signal'].iloc[i]):
            continue
            
        is_up = df['Meta_Signal'].iloc[i] == 1
        
        color = 'lightgreen' if is_up else 'lightcoral'
        alpha = 0.4 if is_up else 0.5
        hatch = '///' if is_future else None
        
        ax3.axvspan(x1, x2, color=color, alpha=alpha, hatch=hatch, edgecolor='none')
        
    ax3.set_title('S&P 500 Price vs KAMA + V5 Meta-Ensemble Predictions (Past & Future)')
    ax3.set_ylabel('S&P 500 Index')
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3)
    
    from matplotlib.patches import Patch
    legend_elements = [
        plt.Line2D([0], [0], color='black', lw=1.5, label='S&P 500 Close'),
        plt.Line2D([0], [0], color='orange', lw=1.5, linestyle='--', label='KAMA'),
        Patch(facecolor='lightgreen', alpha=0.4, label='Predicted Bull (Invest)'),
        Patch(facecolor='lightcoral', alpha=0.5, label='Predicted Bear (Cash)'),
        Patch(facecolor='white', hatch='///', edgecolor='black', label='Future Unknown Data')
    ]
    ax3.legend(handles=legend_elements, loc='upper left', fontsize=10)
    
    plt.tight_layout()
    out_img = '../outputs/SP500_V5_Advanced_Result.png'
    plt.savefig(out_img, dpi=300)
    plt.close()
    print(f"\nSaved V5 final chart to {out_img}")

if __name__ == '__main__':
    run_backtest()
