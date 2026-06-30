import pandas as pd
import numpy as np
import warnings

warnings.filterwarnings('ignore')

def calculate_drawdown(equity_series):
    peaks = equity_series.cummax()
    drawdowns = (equity_series - peaks) / peaks
    return drawdowns.min()

def calculate_sharpe(returns, freq_factor=52):
    # Weekly frequency factor = 52
    if len(returns) < 2 or returns.std() == 0:
        return 0.0
    return (returns.mean() / returns.std()) * np.sqrt(freq_factor)

def run_backtest(close_prices, entries, exits, init_cash=10000.0):
    cash = init_cash
    position = 0.0  # 1.0 means fully invested, 0.0 means cash
    equity = []
    
    # We execute trades on the close of the week the signal occurs
    for i in range(len(close_prices)):
        price = close_prices.iloc[i]
        
        # Check exit signal first
        if position > 0.0 and exits.iloc[i]:
            cash = position * price
            position = 0.0
            
        # Check entry signal
        elif position == 0.0 and entries.iloc[i]:
            position = cash / price
            cash = 0.0
            
        # Calculate current equity value
        current_val = cash if position == 0.0 else position * price
        equity.append(current_val)
        
    equity_series = pd.Series(equity, index=close_prices.index)
    returns = equity_series.pct_change().dropna()
    
    total_ret = (equity_series.iloc[-1] - init_cash) / init_cash
    max_dd = calculate_drawdown(equity_series)
    sharpe = calculate_sharpe(returns)
    
    return total_ret, max_dd, sharpe, equity_series

def main():
    print("Loading KOSPI Master dataset for backtesting...")
    df = pd.read_csv('output/KOSPI.csv', index_col='Date', parse_dates=True)
    df = df.loc[:, ~df.columns.duplicated()]
    df['KOSPI_Close'] = df['KOSPI_Close'].ffill()
    
    # Drop future dates where price doesn't exist
    train_df = df[df['KOSPI_Close'].notna()].copy()
    
    # Calculate KOSPI Hybrid Ensemble v2.0
    train_df['KOSPI_v2'] = (
        train_df['KOSPI_M1980_F24'] * 0.50 + 
        train_df['KOSPI_M2000_F12'] * 0.25 + 
        (100 - train_df['KOSPI_M2000_F6']) * 0.25
    )
    
    # Smooth to reduce weekly noise
    train_df['KOSPI_v2_Smooth'] = train_df['KOSPI_v2'].rolling(4).mean()
    
    print("\nOptimizing Thresholds for KOSPI v2.0 Trading Strategy...")
    best_ret = -100
    best_buy, best_sell = 0, 0
    
    # Grid search for buy/sell triggers
    for buy_th in range(45, 62, 2):
        for sell_th in range(35, 48, 2):
            if buy_th <= sell_th:
                continue
                
            entries = train_df['KOSPI_v2_Smooth'] > buy_th
            exits = train_df['KOSPI_v2_Smooth'] < sell_th
            
            ret, _, _, _ = run_backtest(train_df['KOSPI_Close'], entries, exits)
            
            if ret > best_ret:
                best_ret = ret
                best_buy = buy_th
                best_sell = sell_th
                
    print(f"Optimal Triggers Found: Buy when v2.0 > {best_buy} | Sell when v2.0 < {best_sell}")
    
    # Run the optimal strategy
    entries = train_df['KOSPI_v2_Smooth'] > best_buy
    exits = train_df['KOSPI_v2_Smooth'] < best_sell
    
    ret, max_dd, sharpe, equity_series = run_backtest(train_df['KOSPI_Close'], entries, exits)
    
    # Buy & Hold
    bh_ret = (train_df['KOSPI_Close'].iloc[-1] - train_df['KOSPI_Close'].iloc[0]) / train_df['KOSPI_Close'].iloc[0]
    bh_equity = (train_df['KOSPI_Close'] / train_df['KOSPI_Close'].iloc[0]) * 10000.0
    bh_max_dd = calculate_drawdown(bh_equity)
    bh_sharpe = calculate_sharpe(bh_equity.pct_change().dropna())
    
    # Recent era backtest (2020-2026)
    recent_df = train_df.loc['2020-01-01':].copy()
    entries_recent = recent_df['KOSPI_v2_Smooth'] > best_buy
    exits_recent = recent_df['KOSPI_v2_Smooth'] < best_sell
    
    ret_recent, max_dd_recent, sharpe_recent, _ = run_backtest(recent_df['KOSPI_Close'], entries_recent, exits_recent)
    
    bh_ret_recent = (recent_df['KOSPI_Close'].iloc[-1] - recent_df['KOSPI_Close'].iloc[0]) / recent_df['KOSPI_Close'].iloc[0]
    bh_equity_recent = (recent_df['KOSPI_Close'] / recent_df['KOSPI_Close'].iloc[0]) * 10000.0
    bh_max_dd_recent = calculate_drawdown(bh_equity_recent)
    bh_sharpe_recent = calculate_sharpe(bh_equity_recent.pct_change().dropna())
    
    print("\n" + "="*55)
    print("      KOSPI BACKTEST RESULTS (Full Period: 2007-2026)      ")
    print("="*55)
    print(f"  Benchmark (Buy & Hold) Return     : {bh_ret:.2%}")
    print(f"  Benchmark Max Drawdown            : {bh_max_dd:.2%}")
    print(f"  Benchmark Sharpe Ratio            : {bh_sharpe:.2f}")
    print("-" * 55)
    print(f"  KOSPI Hybrid v2.0 Strategy Return : {ret:.2%}")
    print(f"  KOSPI Hybrid v2.0 Max Drawdown    : {max_dd:.2%}")
    print(f"  KOSPI Hybrid v2.0 Sharpe Ratio    : {sharpe:.2f}")
    
    print("\n" + "="*55)
    print("      KOSPI BACKTEST RESULTS (Recent Era: 2020-2026)      ")
    print("="*55)
    print(f"  Benchmark (Buy & Hold) Return     : {bh_ret_recent:.2%}")
    print(f"  Benchmark Max Drawdown            : {bh_max_dd_recent:.2%}")
    print(f"  Benchmark Sharpe Ratio            : {bh_sharpe_recent:.2f}")
    print("-" * 55)
    print(f"  KOSPI Hybrid v2.0 Strategy Return : {ret_recent:.2%}")
    print(f"  KOSPI Hybrid v2.0 Max Drawdown    : {max_dd_recent:.2%}")
    print(f"  KOSPI Hybrid v2.0 Sharpe Ratio    : {sharpe_recent:.2f}")
    print("="*55)
    
if __name__ == '__main__':
    main()
