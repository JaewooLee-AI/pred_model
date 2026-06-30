import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def calculate_mdd(cum_returns):
    rolling_max = cum_returns.cummax()
    drawdown = cum_returns / rolling_max - 1
    mdd = drawdown.min()
    return mdd, drawdown

def run_backtest():
    print(f"Loading V5-NDQ Meta-Ensemble Predictions for NASDAQ...")
    df = pd.read_csv('../outputs/NASDAQ_V5_Meta_Ensemble.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    df['Weekly_Return'] = df['NASDAQ_Close'].pct_change()
    df['Strategy_Return'] = df['Weekly_Return'] * df['Meta_Signal'].shift(1)
    
    backtest_df = df.dropna(subset=['Strategy_Return']).copy()
    
    print(f"Evaluated Backtest Period: {backtest_df['Date'].min().date()} to {backtest_df['Date'].max().date()}")
    
    backtest_df['BnH_Cum_Return'] = (1 + backtest_df['Weekly_Return']).cumprod()
    backtest_df['Strategy_Cum_Return'] = (1 + backtest_df['Strategy_Return']).cumprod()
    
    years = len(backtest_df) / 52.0
    
    bnh_total_return = backtest_df['BnH_Cum_Return'].iloc[-1] - 1
    bnh_cagr = (1 + bnh_total_return) ** (1/years) - 1
    bnh_mdd, bnh_drawdown = calculate_mdd(backtest_df['BnH_Cum_Return'])
    
    strat_total_return = backtest_df['Strategy_Cum_Return'].iloc[-1] - 1
    strat_cagr = (1 + strat_total_return) ** (1/years) - 1
    strat_mdd, strat_drawdown = calculate_mdd(backtest_df['Strategy_Cum_Return'])
    
    print("\n--- V5-NDQ NASDAQ Backtest Performance Results ---")
    print(f"Period: {years:.1f} Years")
    print(f"[Buy & Hold] CAGR: {bnh_cagr*100:.2f}%, MDD: {bnh_mdd*100:.2f}%, Total: {bnh_total_return*100:.2f}%")
    print(f"[V5-NDQ Stacking Meta-Ensemble] CAGR: {strat_cagr*100:.2f}%, MDD: {strat_mdd*100:.2f}%, Total: {strat_total_return*100:.2f}%")
    
    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(14, 16), gridspec_kw={'height_ratios': [3, 1, 1.5]})
    
    ax1.plot(backtest_df['Date'], backtest_df['BnH_Cum_Return'], label='NASDAQ (Buy & Hold)', color='gray', alpha=0.7)
    ax1.plot(backtest_df['Date'], backtest_df['Strategy_Cum_Return'], label='V5-NDQ Stacking AI', color='blue', linewidth=2)
    ax1.set_yscale('log')
    ax1.set_title(f'Cumulative Return (Log Scale) - V5-NDQ Architecture')
    ax1.set_ylabel('Growth of $1')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    ax2.fill_between(backtest_df['Date'], bnh_drawdown * 100, 0, color='gray', alpha=0.3, label='NASDAQ Drawdown')
    ax2.plot(backtest_df['Date'], strat_drawdown * 100, color='red', linewidth=1.5, label='Strategy Drawdown')
    ax2.set_title('Drawdown (%)')
    ax2.set_ylabel('% Drawdown')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    ax3.plot(df['Date'], df['NASDAQ_Close'], color='black', linewidth=1.5, label='NASDAQ Close')
    ax3.plot(df['Date'], df['KAMA_10'], color='orange', linestyle='--', linewidth=1.5, label='KAMA (Target)')
    
    for i in range(len(df) - 1):
        x1 = df['Date'].iloc[i]
        x2 = df['Date'].iloc[i+1]
        
        is_future = pd.isna(df['Target_KAMA'].iloc[i])
        if pd.isna(df['Meta_Signal'].iloc[i]):
            continue
            
        is_up = df['Meta_Signal'].iloc[i] == 1
        color = 'lightgreen' if is_up else 'lightcoral'
        alpha = 0.4 if is_up else 0.5
        hatch = '///' if is_future else None
        
        ax3.axvspan(x1, x2, color=color, alpha=alpha, hatch=hatch, edgecolor='none')
        
    ax3.set_title('NASDAQ Price vs KAMA + V5-NDQ Predictions (Past & Future)')
    ax3.set_ylabel('NASDAQ Index')
    ax3.set_yscale('log')
    ax3.grid(True, alpha=0.3)
    
    from matplotlib.patches import Patch
    legend_elements = [
        plt.Line2D([0], [0], color='black', lw=1.5, label='NASDAQ Close'),
        plt.Line2D([0], [0], color='orange', lw=1.5, linestyle='--', label='KAMA'),
        Patch(facecolor='lightgreen', alpha=0.4, label='Predicted Bull (Invest)'),
        Patch(facecolor='lightcoral', alpha=0.5, label='Predicted Bear (Cash)'),
        Patch(facecolor='white', hatch='///', edgecolor='black', label='Future Unknown Data')
    ]
    ax3.legend(handles=legend_elements, loc='upper left', fontsize=10)
    
    plt.tight_layout()
    out_img = '../outputs/NASDAQ_V5_NDQ_Final_Result.png'
    plt.savefig(out_img, dpi=300)
    plt.close()
    print(f"\nSaved V5-NDQ final chart to {out_img}")

if __name__ == '__main__':
    run_backtest()
