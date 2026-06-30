import numpy as np
import pandas as pd
from numba import njit

@njit(nopython=True)
def fast_fill_nan(arr):
    out = arr.copy()
    for i in range(out.shape[0]):
        if np.isnan(out[i]):
            if i == 0:
                out[i] = 0.0
            else:
                out[i] = out[i-1]
    return out

@njit(nopython=True)
def compute_gaps(close_arr, open_arr):
    n = close_arr.shape[0]
    bgap = np.zeros(n, dtype=np.float32)
    tgap = np.zeros(n, dtype=np.float32)
    bgap_r = np.zeros(n, dtype=np.float32)
    tgap_r = np.zeros(n, dtype=np.float32)
    
    for i in range(n):
        tgap[i] = close_arr[i] - open_arr[i]
        if open_arr[i] != 0:
            tgap_r[i] = (tgap[i] / open_arr[i]) * 100.0
        
        if i == 0:
            bgap[i] = 0.0
            bgap_r[i] = 0.0
        else:
            bgap[i] = close_arr[i] - close_arr[i-1]
            if close_arr[i-1] != 0:
                bgap_r[i] = (bgap[i] / close_arr[i-1]) * 100.0
                
    return bgap, tgap, bgap_r, tgap_r

@njit(nopython=True)
def create_sequences(x_data, y_data, n_steps, n_futures):
    n = x_data.shape[0]
    n_samples = n - n_steps - n_futures + 1
    
    if n_samples <= 0:
        return np.empty((0, n_steps, x_data.shape[1]), dtype=np.float32), np.empty((0, y_data.shape[1]), dtype=np.float32)
        
    X = np.empty((n_samples, n_steps, x_data.shape[1]), dtype=np.float32)
    y = np.empty((n_samples, y_data.shape[1]), dtype=np.float32)
    
    for i in range(n_samples):
        X[i] = x_data[i : i + n_steps]
        y[i] = y_data[i + n_steps + n_futures - 1]
        
    return X, y

def load_and_preprocess_data(csv_path, start_date=None, end_date=None):
    # Load and basic resample
    df = pd.read_csv(csv_path, index_col=0, parse_dates=True)
    if start_date:
        df = df[df.index >= pd.to_datetime(start_date)]
    if end_date:
        df = df[df.index <= pd.to_datetime(end_date)]
        
    # Weekly resample matching original logic
    # Original logic grouped by 'W' and took first Open and last Close
    week_groups = df.resample('W')
    df_week = pd.DataFrame({
        'Open': week_groups['Open'].first(),
        'Close': week_groups['Close'].last()
    }).dropna()
    
    # Numba vectorized feature calculation
    close_arr = df_week['Close'].to_numpy(dtype=np.float32)
    open_arr = df_week['Open'].to_numpy(dtype=np.float32)
    
    bgap, tgap, bgap_r, tgap_r = compute_gaps(close_arr, open_arr)
    
    df_week['BGAP'] = bgap
    df_week['TGAP'] = tgap
    df_week['BGAP_R'] = bgap_r
    df_week['TGAP_R'] = tgap_r
    
    # Prepare X_train equivalent
    # The LSTM originally only trained on TGAP_R!
    # "all_data = stock[['TGAP_R']].round(2)"
    X_features = df_week[['TGAP_R']].to_numpy(dtype=np.float32)
    
    # Target features
    # "all_data1 = stock[['DDD', 'Close', 'Open', 'BGAP', 'TGAP', 'BGAP_R', 'TGAP_R']].round(2)"
    # DDD is date, we can skip it for numpy.
    Y_features = df_week[['Close', 'Open', 'BGAP', 'TGAP', 'BGAP_R', 'TGAP_R']].to_numpy(dtype=np.float32)
    
    return df_week, X_features, Y_features

def get_training_data(X_features, Y_features, n_steps, n_futures):
    X_seq, Y_seq = create_sequences(X_features, Y_features, n_steps, n_futures)
    return X_seq, Y_seq
