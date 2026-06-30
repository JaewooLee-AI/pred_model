#!/usr/bin/env python
# coding: utf-8
"""Optimized PyTorch F6 momentum feature generator for M1980.

Generates the F6 prediction score (percentage of 100 model runs voting positive)
for the M1980 model.
Uses multiprocessing on CPU for maximum speed and stability.
"""

import os
import time
import gc
import warnings
import argparse
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore')

# -----------------------------
# Config
# -----------------------------
START_DATE = '1995-01-01'
END_DATE = '2026-05-22'
FILENAME = 'datasets/10yusy_b_d_1980.csv'

REPEAT = 50
EPOCHS = 50
T_DURATION = 450
T_POS = 450
T_TERM = 0
T_TD = 10
T_RATE = 0.60
T_FUTURE = 50

T_VER = "F6"
n_futures = T_FUTURE
n_steps = 6  # F6 mode

LR = 0.001
BATCH_SIZE = 32

# -----------------------------
# Reproducibility
# -----------------------------
SEED = 42
import random
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DL_GEN = torch.Generator()
DL_GEN.manual_seed(SEED)

# CPU-only child processes to avoid MPS crashes under multiprocessing
DEVICE = torch.device("cpu")
torch.set_num_threads(1)  # Maximize throughput across multiple processes

# -----------------------------
# Helpers
# -----------------------------
def DataReader():
    return pd.read_csv(FILENAME, index_col=0, parse_dates=True)

def rangelist(from_dt, to_dt):
    data = DataReader()
    dateFormatter = "%Y-%m-%d"
    from_date = datetime.strptime(from_dt, dateFormatter)
    to_date = datetime.strptime(to_dt, dateFormatter)

    i = 0
    start = 0
    end = 0
    for d in data.index:
        if d >= from_date:
            start = i
            break
        i += 1

    i = 0
    for d in data.index:
        if d >= to_date:
            end = i
            break
        i += 1

    return data[start:end+1]

def to_float32_array(obj):
    if isinstance(obj, pd.DataFrame):
        tmp = obj.replace('', np.nan)
        tmp = tmp.apply(pd.to_numeric, errors='coerce')
        return tmp.to_numpy(dtype=np.float32)
    if isinstance(obj, pd.Series):
        tmp = obj.replace('', np.nan)
        tmp = pd.to_numeric(tmp, errors='coerce')
        return tmp.to_numpy(dtype=np.float32)
    arr = np.asarray(obj)
    if arr.dtype.kind in {'U', 'S', 'O'}:
        flat = pd.Series(arr.reshape(-1)).replace('', np.nan)
        flat = pd.to_numeric(flat, errors='coerce').to_numpy(dtype=np.float32)
        return flat.reshape(arr.shape)
    return arr.astype(np.float32, copy=False)

def init_data(test_date, stock):
    dateString = test_date
    dateFormatter = "%Y-%m-%d"
    tst_date = datetime.strptime(dateString, dateFormatter)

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
    all_data_len = len(stock_week)
    return stock_week, all_data_len

def reform_data(stock):
    if 'Close' not in stock.columns or 'Open' not in stock.columns:
        raise KeyError("reform_data() requires 'Close' and 'Open' columns")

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

# ---------------------------------------------------------
# F6 Model Architecture
# ---------------------------------------------------------
class LSTM_model(nn.Module):
    def __init__(self, n_steps, n_features):
        super(LSTM_model, self).__init__()
        self.lstm = nn.LSTM(n_features, 100, num_layers=2, batch_first=True)
        self.fc = nn.Linear(100, n_features)
        
        # Weight initialization
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                nn.init.zeros_(param.data)
                
                # Forget gate bias = 0.5 for short-term responsiveness
                n = param.size(0)
                param.data[n//4:n//2].fill_(0.5)
                
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

def train_model(model: nn.Module, X: np.ndarray, y: np.ndarray):
    model.train()
    X_t = torch.from_numpy(X).to(DEVICE)
    y_t = torch.from_numpy(y).to(DEVICE)

    ds = TensorDataset(X_t, y_t)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False, num_workers=0, generator=DL_GEN)

    optim = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    for _ in range(EPOCHS):
        for xb, yb in loader:
            optim.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb.float())
            loss.backward()
            optim.step()

def multi_test(pred_np: np.ndarray, result_row, model: nn.Module):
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

# -----------------------------
# Worker Function
# -----------------------------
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

def run_one_date(T_DATE: str):
    try:
        # Re-seed for each process to ensure deterministic run-to-run behavior
        SEED = 42
        torch.manual_seed(SEED)
        np.random.seed(SEED)
        
        stock_all_local = DataReader()
        stock, all_data_len = init_data(T_DATE, stock_all_local)
        df, df1 = reform_data(stock)
        n_features = np.array(df).shape[1]

        a_all, a_60, a_70, a_80 = 0, 0, 0, 0
        dataset_all = to_float32_array(df)
        real_value_all = to_float32_array(df1)

        for x in range(REPEAT):
            pos, duration, TD = _safe_pos_duration(T_POS, T_DURATION, T_TD, all_data_len)
            if pos is None:
                return None

            t_rcal = t_rput = t_tcal = t_tput = 0
            t_s = t_f = t_p = 0
            t_v1 = t_v2 = 0
            t_sc = t_sp = t_fc = t_fp = 0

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

                if t_rel > 0:
                    t_rcal += 1
                elif t_rel < 0:
                    t_rput += 1

                if t_pred > 0:
                    t_tcal += 1
                elif t_pred < 0:
                    t_tput += 1

                skip_flag = 0
                stock_count = 1

                if skip_flag == 0:
                    if t_pred > 0 and t_rel > 0:
                        t_s += 1; t_sc += 1
                        t_v1 += abs(t_rel) * stock_count
                        stock_count = check_result(before_result, stock_count, 1)
                        before_result = 1
                    elif t_pred < 0 and t_rel < 0:
                        t_s += 1; t_sp += 1
                        t_v1 += abs(t_rel) * stock_count
                        stock_count = check_result(before_result, stock_count, 1)
                        before_result = 1
                    elif t_pred < 0 and t_rel > 0:
                        if before_result == 0:
                            skip_flag = 1
                        t_f += 1; t_fp += 1
                        t_v2 -= abs(t_rel) * stock_count
                        stock_count = check_result(before_result, stock_count, 0)
                        before_result = 0
                    elif t_pred > 0 and t_rel < 0:
                        if before_result == 0:
                            skip_flag = 1
                        t_f += 1; t_fc += 1
                        t_v2 -= abs(b_rel) * stock_count
                        stock_count = check_result(before_result, stock_count, 0)
                        before_result = 0
                    else:
                        t_p += 1
                else:
                    t_p += 1
                    if (t_pred > 0 and t_rel > 0) or (t_pred < 0 and t_rel < 0):
                        skip_flag = 0

                pos += 1

            s_rate = t_s / (t_s + t_f) if (t_s + t_f) > 0 else 0.0

            if s_rate >= 0.8:
                a_80 += 1
            elif 0.7 <= s_rate < 0.8:
                a_70 += 1
            elif 0.6 <= s_rate < 0.7:
                a_60 += 1

            a_all = a_80 + a_70 + a_60

            del model
            gc.collect()

        f_date = datetime.strptime(T_DATE, "%Y-%m-%d")
        end_date = f_date + timedelta(days=7 * n_futures)
        E_DATE = end_date.strftime("%Y-%m-%d")

        score = (a_all * 100) / REPEAT
        print(f"[10YUSB_M1980_F6] Completed {T_DATE} -> E_DATE {E_DATE} | score: {score:.1f}% (a_all={a_all})")
        return E_DATE, int(score)

    except Exception as e:
        print(f"[10YUSB_M1980_F6] Error processing {T_DATE}: {e}")
        return None

# -----------------------------
# Main Block
# -----------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--benchmark', action='store_true', help='Run on the last 5 dates only for benchmarking')
    args = parser.parse_args()

    stock_all = DataReader()
    test_list = rangelist(START_DATE, END_DATE)
    test1 = [g for n, g in test_list.groupby(pd.Grouper(freq='W'))]
    
    pred_date = []
    for d in test1:
        if len(d) != 0:
            pred_date.append(d.index.max().strftime("%Y-%m-%d"))

    if args.benchmark:
        pred_date = pred_date[-5:]
        print(f"BENCHMARK MODE: Processing last 5 dates: {pred_date}")
    else:
        print(f"TOTAL DATES TO PROCESS: {len(pred_date)}")

    from multiprocessing import Pool, set_start_method
    try:
        set_start_method("spawn")
    except RuntimeError:
        pass

    start_time = time.time()
    
    with Pool(processes=8) as pool:
        results = pool.map(run_one_date, pred_date)

    # Filter invalid and format
    results = [r for r in results if r is not None]
    
    # Save output CSV
    os.makedirs('output', exist_ok=True)
    df_out = pd.DataFrame(results, columns=['Date', '10YUSB_M1980_F6'])
    df_out = df_out.sort_values('Date')
    
    out_filename = 'output/10YUSB_M1980_F6.csv'
    if args.benchmark:
        out_filename = 'output/10YUSB_M1980_F6.csv'
        
    df_out.to_csv(out_filename, index=False)
    
    elapsed = time.time() - start_time
    print(f"\n[10YUSB_M1980_F6] Finished! Total elapsed time: {elapsed:.2f}s. Saved to {out_filename}")
