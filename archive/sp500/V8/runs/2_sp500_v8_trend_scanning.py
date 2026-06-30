import pandas as pd
import numpy as np
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

def get_trend_scanning_labels(price_series, t_events, min_window=5, max_window=30):
    """
    Trend Scanning Method
    Iterates over varying window lengths to find the most significant trend (max abs t-value).
    """
    out = pd.DataFrame(index=t_events, columns=['t_value', 'Target_TS'])
    
    for t in t_events:
        max_abs_t = 0
        best_t = 0
        
        # We need future prices
        if t + max_window >= len(price_series):
            continue
            
        for w in range(min_window, max_window + 1):
            y = price_series.iloc[t: t+w].values
            if len(y) < 5: continue
            
            X = np.arange(len(y))
            X = sm.add_constant(X)
            
            # OLS
            try:
                model = sm.OLS(y, X)
                res = model.fit()
                t_val = res.tvalues[1] # t-stat of the slope
                
                if abs(t_val) > max_abs_t:
                    max_abs_t = abs(t_val)
                    best_t = t_val
            except:
                pass
                
        out.loc[t, 't_value'] = best_t
        # Assign 1 for UP, 0 for DOWN/FLAT
        if best_t > 0:
            out.loc[t, 'Target_TS'] = 1.0
        else:
            out.loc[t, 'Target_TS'] = 0.0
            
    return out

def run_trend_scanning():
    print("V8 Trend Scanning...")
    df = pd.read_csv('../outputs/SP500_V8_Features.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    
    # We only compute Trend Scanning on historical data (before proxy kicks in)
    # The proxy is generated after 2026-05-22, so we can use all available rows
    # But for safety, we only use actual historical labels for training
    
    price_series = np.log(df['SP500_Close'].replace(0, np.nan).dropna())
    t_events = price_series.index
    
    ts_labels = get_trend_scanning_labels(price_series, t_events, min_window=5, max_window=30)
    
    df['Target_TS'] = ts_labels['Target_TS']
    df['TS_t_value'] = ts_labels['t_value']
    
    df.to_csv('../outputs/SP500_V8_Features_TS.csv', index=False)
    print("V8 Trend Scanning Complete.")

if __name__ == '__main__':
    run_trend_scanning()
