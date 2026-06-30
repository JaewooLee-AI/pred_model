import os
import time
import gc
import warnings
from datetime import datetime, timedelta
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from multiprocessing import Pool

warnings.filterwarnings('ignore')

# -----------------------------
# Configuration
# -----------------------------
SEED = 42
EPOCHS = 50
BATCH_SIZE = 32
LR = 0.001
T_DURATION = 450
T_POS = 450
T_TD = 10
T_RATE = 0.60
T_FUTURE = 50

# Devices
DEVICE = torch.device("cpu") # CPU is safe and fast for multiprocessing
DL_GEN = torch.Generator()
DL_GEN.manual_seed(SEED)

def to_float32_array(obj):
    if isinstance(obj, pd.DataFrame):
        tmp = obj.replace('', np.nan).apply(pd.to_numeric, errors='coerce')
        return tmp.to_numpy(dtype=np.float32)
    if isinstance(obj, pd.Series):
        tmp = obj.replace('', np.nan)
        tmp = pd.to_numeric(tmp, errors='coerce')
        return tmp.to_numpy(dtype=np.float32)
    return np.asarray(obj).astype(np.float32, copy=False)

def init_data(test_date, stock):
    tst_date = datetime.strptime(test_date, "%Y-%m-%d")
    week = [g for n, g in stock.groupby(pd.Grouper(freq='W'))]

    df_date, df_open, df_close = [], [], []
    for d in week:
        if d.index.max() <= tst_date:
            if len(d) != 0:
                s_date = d.index.min()
                e_date = d.index.max()
                df_date.append(e_date)
                df_open.append(d['Open'][s_date])
                df_close.append(d['Close'][e_date])

    stock_week = pd.DataFrame({'Date': df_date, 'Open': df_open, 'Close': df_close}, index=df_date)
    stock_week = stock_week.astype({'Open': 'float', 'Close': 'float'})
    return stock_week, len(stock_week)

def reform_data(stock):
    close = stock['Close'].astype(float)
    open_ = stock['Open'].astype(float)

    bgap = close.diff()
    tgap = close - open_
    bgap_r = bgap / close.shift(1)
    tgap_r = tgap / open_

    stock = stock.copy()
    stock.loc[:, 'BGAP'] = bgap.fillna(0.0)
    stock.loc[:, 'TGAP'] = tgap.fillna(0.0)
    stock.loc[:, 'BGAP_R'] = (bgap_r * 100).fillna(0.0)
    stock.loc[:, 'TGAP_R'] = (tgap_r * 100).fillna(0.0)
    stock.loc[:, 'DDD'] = stock.index.astype(str)

    all_data = stock[['TGAP_R']].round(2)
    all_data1 = stock[['DDD', 'Close', 'Open', 'BGAP', 'TGAP', 'BGAP_R', 'TGAP_R']].round(2)
    return all_data, all_data1

def split_sequences(sequences, n_steps, n_future):
    X, y = [], []
    for i in range(len(sequences)):
        end_ix = i + n_steps
        if end_ix > len(sequences) - 1 - n_future:
            break
        seq_x, seq_y = sequences[i:end_ix, :], sequences[end_ix + n_future, :]
        X.append(seq_x)
        y.append(seq_y)
    return np.array(X), np.array(y)

def mk_train_data(dataset, pos, duration, n_steps, n_futures):
    sel_dataset = dataset[pos:pos + duration]
    X, y = split_sequences(sel_dataset, n_steps, n_futures)
    return X, y

def mk_pred_result(dataset, real_value, pos, duration, n_steps, n_features):
    n_ds = len(dataset)
    n_rv = len(real_value)
    if duration <= 0 or pos < 0 or pos >= n_ds or pos >= n_rv:
        return None, None
    end_ds = min(pos + duration, n_ds)
    end_rv = min(pos + duration + 1, n_rv)
    if end_ds <= pos or end_rv <= pos:
        return None, None
    sel_dataset = dataset[pos:end_ds]
    if sel_dataset.shape[0] < n_steps:
        return None, None
    pred = sel_dataset[-n_steps:, :n_features].reshape(1, n_steps, n_features).astype(np.float32)
    result = real_value[pos:end_rv][-1]
    return pred, result

class LSTM_model(nn.Module):
    def __init__(self, n_steps, n_features):
        super(LSTM_model, self).__init__()
        self.lstm = nn.LSTM(n_features, 100, num_layers=2, batch_first=True)
        self.fc = nn.Linear(100, n_features)
        
        # Parity Forget bias initialization
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                nn.init.zeros_(param.data)
                n = param.size(0)
                param.data[n//4:n//2].fill_(0.5) # forget bias to 0.5
                
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

def train_model(model, X, y):
    model.train()
    X_t = torch.from_numpy(X).to(DEVICE)
    y_t = torch.from_numpy(y).to(DEVICE)
    ds = TensorDataset(X_t, y_t)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False, num_workers=0, generator=DL_GEN)
    optim = torch.optim.Adam(model.parameters(), lr=LR, eps=1e-07)
    loss_fn = nn.MSELoss()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            optim.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb.float())
            loss.backward()
            optim.step()

def multi_test(pred_np, result_row, model):
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(pred_np).to(DEVICE)
        yhat = model(x)
        pred_data = yhat.detach().cpu().numpy()

    tdiff = float(pred_data[0][0])
    if tdiff > 0:
        return 1
    if tdiff < 0:
        return -1
    return 0

def check_result(b_result, s_count, t_result):
    if b_result == 1 and t_result == 1:
        if s_count > 1:
            s_count -= 1
    elif b_result == 1 and t_result == 0:
        s_count += 1
    elif b_result == 0 and t_result == 0:
        s_count += 1
    else:
        s_count = 1
    return 1

def _safe_pos_duration(pos0, duration0, td0, n):
    duration = int(duration0)
    td = int(td0)
    pos = int(pos0)
    if n <= 0:
        return None, None, None
    duration = max(1, min(duration, n - 1))
    max_pos = n - duration - td
    if max_pos < 0:
        duration = n - td
        if duration <= 1:
            return None, None, None
        max_pos = n - duration - td
    pos = max(0, min(pos, max_pos))
    return pos, duration, td

# Worker for single repeat
def run_single_repeat(args):
    repeat_idx, T_DATE, dataset_all, real_value_all, all_data_len, n_steps, n_futures, n_features, seed_val = args
    
    # Set seed for this worker to ensure deterministic but unique initializations
    torch.manual_seed(seed_val)
    np.random.seed(seed_val)
    
    pos, duration, TD = _safe_pos_duration(T_POS, T_DURATION, T_TD, all_data_len)
    if pos is None:
        return 0
        
    t_s = t_f = 0
    
    model = LSTM_model(n_steps=n_steps, n_features=n_features).to(DEVICE)
    X, y = mk_train_data(dataset_all, pos, duration, n_steps, n_futures)
    train_model(model, X, y)
    
    before_result = 1
    stock_count = 1
    skip_flag = 0
    
    _warmup = all_data_len - pos - duration - TD
    if _warmup > 0:
        pos += _warmup
        
    for i in range(TD):
        pred, result = mk_pred_result(dataset_all, real_value_all, pos, duration, n_steps, n_features)
        if pred is None or result is None:
            break
            
        b_rel = float(np.nan_to_num(result[3], nan=0.0))
        t_rel = float(np.nan_to_num(result[4], nan=0.0))
        t_pred = multi_test(pred, result, model)
        
        skip_flag = 0
        stock_count = 1
        
        if skip_flag == 0:
            if t_pred > 0 and t_rel > 0:
                t_s += 1
                stock_count = check_result(before_result, stock_count, 1)
                before_result = 1
            elif t_pred < 0 and t_rel < 0:
                t_s += 1
                stock_count = check_result(before_result, stock_count, 1)
                before_result = 1
            elif t_pred < 0 and t_rel > 0:
                t_f += 1
                stock_count = check_result(before_result, stock_count, 0)
                before_result = 0
            elif t_pred > 0 and t_rel < 0:
                t_f += 1
                stock_count = check_result(before_result, stock_count, 0)
                before_result = 0
        pos += 1
        
    s_rate = t_s / (t_s + t_f) if (t_s + t_f) > 0 else 0.0
    return 1 if s_rate >= T_RATE else 0

def benchmark_date(filename, test_date, n_steps):
    stock_all = pd.read_csv(filename, index_col=0, parse_dates=True)
    stock, all_data_len = init_data(test_date, stock_all)
    df, df1 = reform_data(stock)
    n_features = np.array(df).shape[1]
    
    dataset_all = to_float32_array(df)
    real_value_all = to_float32_array(df1)
    
    # We will run 100 repeats
    repeats = 100
    args_list = []
    for r in range(repeats):
        # Unique seed for each repeat to prevent duplicate weights
        seed_val = SEED + r * 1000
        args_list.append((r, test_date, dataset_all, real_value_all, all_data_len, n_steps, T_FUTURE, n_features, seed_val))
        
    # Use Pool to run repeats in parallel
    with Pool(processes=8) as pool:
        successes = pool.map(run_single_repeat, args_list)
        
    # Calculate score at 50 repeats and 100 repeats
    score_50 = sum(successes[:50]) * 100 / 50
    score_100 = sum(successes) * 100 / 100
    abs_diff = abs(score_50 - score_100)
    
    return score_50, score_100, abs_diff

if __name__ == "__main__":
    test_dates = ['2025-01-10', '2025-08-08', '2026-02-27']
    filename = 'data/raw/^kospi_d_1980.csv'
    n_steps = 12 # F12
    
    print("Benchmarking KOSPI M1980 F12 Score Convergence:")
    print("=" * 70)
    print(f"{'Test Date':<15} | {'Score (50 Repeats)':<20} | {'Score (100 Repeats)':<20} | {'Abs Diff':<10}")
    print("-" * 70)
    
    total_diff = 0
    for dt in test_dates:
        t0 = time.time()
        score_50, score_100, diff = benchmark_date(filename, dt, n_steps)
        t1 = time.time()
        print(f"{dt:<15} | {score_50:<20.1f} | {score_100:<20.1f} | {diff:<10.1f} (Time: {t1-t0:.1f}s)")
        total_diff += diff
        
    mean_diff = total_diff / len(test_dates)
    print("=" * 70)
    print(f"Mean Absolute Difference: {mean_diff:.1f}%")
