import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Load Data
df_1980 = pd.read_csv('docs/SP500_M1980.csv', index_col='Date', parse_dates=True)
df_1980 = df_1980.sort_index()

# 2. Compute the Best Feature: Spread_1980_MA4
df_1980['Spread_1980'] = df_1980['SP500_M1980_F24'] - df_1980['SP500_M1980_F12']
df_1980['Spread_1980_MA4'] = df_1980['Spread_1980'].rolling(4).mean()

# 3. Drop NA (first 3 rows due to MA4)
df_1980 = df_1980.dropna()

# 4. Calculate Weekly Returns of SP500
df_1980['SP500_Return'] = df_1980['SP500_Close'].pct_change()
df_1980 = df_1980.dropna() # Drop first row of returns

# 5. Define Strategy Logic
# Strategy: If last week's Spread_1980_MA4 > 0, we hold SP500 this week. Else we hold Cash (0 return).
# Note: We must shift the signal by 1 week to avoid lookahead bias! 
# We use the signal available at the END of last week to trade THIS week.
df_1980['Signal'] = (df_1980['Spread_1980_MA4'].shift(1) > 0).astype(int)

# Default to 0 for the first shifted row
df_1980['Signal'] = df_1980['Signal'].fillna(0)

# Calculate Strategy Returns
df_1980['Strategy_Return'] = df_1980['SP500_Return'] * df_1980['Signal']

# 6. Calculate Cumulative Returns
df_1980['Cum_SP500'] = (1 + df_1980['SP500_Return']).cumprod()
df_1980['Cum_Strategy'] = (1 + df_1980['Strategy_Return']).cumprod()

# 7. Calculate MDD
def calculate_mdd(cum_returns):
    peak = cum_returns.expanding(min_periods=1).max()
    drawdown = (cum_returns / peak) - 1
    return drawdown.min()

sp500_mdd = calculate_mdd(df_1980['Cum_SP500'])
strategy_mdd = calculate_mdd(df_1980['Cum_Strategy'])

final_sp500_return = df_1980['Cum_SP500'].iloc[-1] - 1
final_strategy_return = df_1980['Cum_Strategy'].iloc[-1] - 1

# 8. Plot and Save
plt.figure(figsize=(12, 6))
plt.plot(df_1980.index, df_1980['Cum_SP500'], label=f'S&P 500 Buy & Hold (MDD: {sp500_mdd*100:.1f}%)', color='gray', alpha=0.7)
plt.plot(df_1980.index, df_1980['Cum_Strategy'], label=f'M1980 Spread Strategy (MDD: {strategy_mdd*100:.1f}%)', color='blue')
plt.title(f'Cumulative Returns: SP500 vs M1980 Spread Strategy\n(1996 - 2027)')
plt.xlabel('Date')
plt.ylabel('Cumulative Return (1.0 = 0%)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('/Users/jwlee/.gemini/antigravity/brain/a66ef35c-9936-4782-8010-ba4b19924680/assets/backtest_result.png')

print("=== BACKTEST RESULTS ===")
print(f"Period: {df_1980.index[0].date()} to {df_1980.index[-1].date()}")
print(f"S&P 500 Total Return: {final_sp500_return*100:.1f}%")
print(f"S&P 500 MDD: {sp500_mdd*100:.1f}%")
print("-" * 25)
print(f"Strategy Total Return: {final_strategy_return*100:.1f}%")
print(f"Strategy MDD: {strategy_mdd*100:.1f}%")
print("========================")
