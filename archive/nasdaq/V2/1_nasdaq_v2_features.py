import pandas as pd
import numpy as np
from statsmodels.tsa.stattools import adfuller

print("Loading data for Feature Engineering...")
df = pd.read_csv('outputs/NASDAQ_V2_Initial_Ensemble.csv')
df['Date'] = pd.to_datetime(df['Date'])
df.sort_values('Date', inplace=True)

# 1. Fractional Differentiation with Dynamic d (ADF test)
def get_weights(d, size):
    w = [1.]
    for k in range(1, size):
        w_ = -w[-1] / k * (d - k + 1)
        w.append(w_)
    return np.array(w[::-1]).reshape(-1, 1)

def frac_diff(series, d, thres=1e-5):
    w = get_weights(d, len(series))
    w_ = w[np.abs(w) >= thres]
    if len(w_) == 0:
        w_ = w[-1:]
    
    diff_series = pd.Series(index=series.index, dtype=float)
    for i in range(len(w_) - 1, len(series)):
        window = series.iloc[i - len(w_) + 1 : i + 1]
        diff_series.iloc[i] = np.dot(w_.T, window)[0]
    return diff_series

def optimize_d_and_diff(series, thres=1e-5):
    series = series.dropna()
    if len(series) < 100: return series
    
    best_d = 1.0
    best_diff = series.diff()
    for d in np.arange(0.05, 1.05, 0.05):
        try:
            diff_s = frac_diff(series, d, thres)
            diff_s_clean = diff_s.dropna()
            if len(diff_s_clean) > 30:
                res = adfuller(diff_s_clean, maxlag=1, regression='c', autolag=None)
                if res[1] < 0.05:
                    best_d = d
                    best_diff = diff_s
                    break
        except:
            continue
            
    print(f"Optimized d for {series.name}: {best_d:.2f}")
    return best_diff

print("Computing Dynamic Fractional Differentiation...")
target_cols = [c for c in df.columns if 'F24' in c or 'F12' in c or 'F6' in c]
for col in target_cols:
    if 'VOL' in col: continue
    if df[col].notna().sum() > 100:
        diff_col = f'{col}_FracDiff'
        df[diff_col] = optimize_d_and_diff(df[col])

# 2. Spreads & Skewness
print("Computing Spreads and Rolling Skewness...")
if 'NASDAQ_M2000_F12' in df.columns and 'NASDAQ_M1980_F12' in df.columns:
    df['Spread_M2000_M1980_F12'] = df['NASDAQ_M2000_F12'] - df['NASDAQ_M1980_F12']
if 'NASDAQ_M2000_F6' in df.columns and 'NASDAQ_M1980_F6' in df.columns:
    df['Spread_M2000_M1980_F6'] = df['NASDAQ_M2000_F6'] - df['NASDAQ_M1980_F6']

df['ROC_5'] = df['NASDAQ_Close'].pct_change(5)
df['ROC_10'] = df['NASDAQ_Close'].pct_change(10)
df['Skew_3'] = df['NASDAQ_Close'].rolling(3).skew()
df['Skew_5'] = df['NASDAQ_Close'].rolling(5).skew()
df['Skew_10'] = df['NASDAQ_Close'].rolling(10).skew()

# 3. Downside Volatility (For V2 Fallback Logic)
print("Computing Downside Volatility...")
weekly_returns = df['NASDAQ_Close'].pct_change()
downside_returns = weekly_returns.copy()
downside_returns[downside_returns > 0] = 0.0
# Rolling 20-week downside deviation
df['Downside_Vol_20'] = downside_returns.rolling(window=20).std()

for col in df.columns:
    if 'FracDiff' in col or 'Spread' in col or 'Skew' in col or 'ROC' in col or 'Downside' in col:
        df[col] = df[col].bfill().fillna(0)

df.to_csv('outputs/NASDAQ_V2_Features.csv', index=False)
print("Saved feature-engineered dataset to outputs/NASDAQ_V2_Features.csv")
