#!/usr/bin/env python
# coding: utf-8
"""Benchmark script to compare REPEAT=50 vs REPEAT=100 for USDKRW F12 prediction.
Uses multiprocessing to evaluate the tradeoff between computation time and score stability.
"""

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

warnings.filterwarnings('ignore')

# -----------------------------
# Global Config
# -----------------------------
START_DATE = '2024-01-01'
END_DATE = '2026-05-22'
FILENAME = 'datasets/usdkrw_d_1980.csv'

EPOCHS = 50
T_DURATION = 450
T_POS = 450
T_TD = 10
T_FUTURE = 12
n_futures = T_FUTURE
n_steps = 12 

LR = 0.001
BATCH_SIZE = 32
DEVICE = torch.device("cpu")
torch.set_num_threads(1)

# Global variables to be set per worker
WORKER_REPEAT = 50

# -----------------------------
# Helpers
# -----------------------------
def DataReader():
    return pd.read_csv(FILENAME, index_col=0, parse_dates=True)

def to_float32_array(obj):
    if isinstance(obj, pd.DataFrame):
        tmp = obj.replace('', np.nan)
        tmp = tmp.apply(pd.to_numeric, errors='coerce')
        return tmp.to_numpy(dtype=np.float32)
    return np.asarray(obj).astype(np.float32, copy=False)

def init_data(test_date, stock):
    dateFormatter = "%Y-%m-%d"
    tst_date = datetime.strptime(test_date, dateFormatter)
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
    return stock_week.astype({'Open': 'float', 'Close': 'float'}), len(stock_week)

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

    all_data1 = stock[['DDD', 'Close', 'Open', 'BGAP', 'TGAP', 'BGAP_R', 'TGAP_R']].round(2)
    return None, all_data1

def split_sequences(sequences, n_steps, n_future):
    X, y = [], []
    for i in range(len(sequences)):
        end_ix = i + n_steps
        if end_ix > len(sequences) - 1 - n_future:
            break
        X.append(sequences[i:end_ix, :])
        y.append(sequences[end_ix + n_future, :])
    return np.array(X), np.array(y)

# -----------------------------
# Model
# -----------------------------
class LSTM_model(nn.Module):
    def __init__(self, n_steps, n_features):
        super().__init__()
        self.lstm = nn.LSTM(n_features, 100, num_layers=2, batch_first=True)
        self.fc = nn.Linear(100, n_features)
        
        for name, param in self.named_parameters():
            if 'weight_ih' in name: nn.init.xavier_uniform_(param.data)
            elif 'weight_hh' in name: nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                nn.init.zeros_(param.data)
                n = param.size(0)
                param.data[n//4:n//2].fill_(0.5)
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])

def multi_test(pred_np, result_row, model):
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(pred_np).to(DEVICE)
        yhat = model(x)
    tdiff = float(yhat.detach().cpu().numpy()[0][0])
    if tdiff > 0: return 1
    if tdiff < 0: return -1
    return 0

# -----------------------------
# Worker
# -----------------------------
def run_one_date(T_DATE):
    global WORKER_REPEAT
    torch.manual_seed(42)
    np.random.seed(42)
    DL_GEN = torch.Generator()
    DL_GEN.manual_seed(42)

    stock, n = init_data(T_DATE, DataReader())
    _, df1 = reform_data(stock)
    dataset = to_float32_array(df1.drop(columns=['DDD']))
    n_features = dataset.shape[1]
    
    a_all = 0
    for _ in range(WORKER_REPEAT):
        pos, duration, TD = T_POS, T_DURATION, T_TD
        if pos + duration + TD + n_futures + n_steps >= n:
            pos = max(0, n - duration - TD - n_futures - n_steps - 1)
            
        model = LSTM_model(n_steps, n_features).to(DEVICE)
        sel = dataset[pos:pos+duration]
        X, y = split_sequences(sel, n_steps, n_futures)
        
        # Train
        model.train()
        loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)), 
                            batch_size=BATCH_SIZE, shuffle=False, generator=DL_GEN)
        optim = torch.optim.Adam(model.parameters(), lr=LR)
        loss_fn = nn.MSELoss()
        for _ in range(EPOCHS):
            for xb, yb in loader:
                optim.zero_grad(set_to_none=True)
                loss_fn(model(xb), yb.float()).backward()
                optim.step()

        # Test
        t_s, t_f = 0, 0
        p = pos + duration
        for _ in range(TD):
            if p + n_steps >= len(dataset) or p + n_steps + n_futures >= len(dataset):
                break
            pred_in = dataset[p:p+n_steps].reshape(1, n_steps, n_features)
            res_val = dataset[p+n_steps+n_futures]
            t_rel = res_val[4] # TGAP
            
            t_pred = multi_test(pred_in, res_val, model)
            if t_pred > 0 and t_rel > 0: t_s += 1
            elif t_pred < 0 and t_rel < 0: t_s += 1
            elif t_pred < 0 and t_rel > 0: t_f += 1
            elif t_pred > 0 and t_rel < 0: t_f += 1
            p += 1
            
        s_rate = t_s / (t_s + t_f) if (t_s + t_f) > 0 else 0.0
        if s_rate >= 0.6: a_all += 1
        
        del model
        gc.collect()

    score = (a_all * 100) / WORKER_REPEAT
    return T_DATE, score

# -----------------------------
# Main Benchmark Logic
# -----------------------------
def init_worker(repeat_val):
    global WORKER_REPEAT
    WORKER_REPEAT = repeat_val

if __name__ == "__main__":
    from multiprocessing import Pool, set_start_method
    try: set_start_method("spawn")
    except: pass

    # Get last 5 dates for quick benchmark
    test_list = DataReader().loc[START_DATE:]
    week_groups = [g for n, g in test_list.groupby(pd.Grouper(freq='W'))]
    dates = [d.index.max().strftime("%Y-%m-%d") for d in week_groups if len(d)>0][-5:]
    
    print(f"--- STARTING BENCHMARK FOR {len(dates)} DATES ---")
    print(f"Dates to test: {dates}")
    
    # Run 50 repeats
    print("\n[1] Running REPEAT=50...")
    t0 = time.time()
    with Pool(processes=5, initializer=init_worker, initargs=(50,)) as pool:
        res_50 = pool.map(run_one_date, dates)
    time_50 = time.time() - t0
    dict_50 = {d: s for d, s in res_50}
    
    # Run 100 repeats
    print(f"\n[2] Running REPEAT=100...")
    t0 = time.time()
    with Pool(processes=5, initializer=init_worker, initargs=(100,)) as pool:
        res_100 = pool.map(run_one_date, dates)
    time_100 = time.time() - t0
    dict_100 = {d: s for d, s in res_100}
    
    # Report
    print("\n=======================================================")
    print("                BENCHMARK RESULTS (USDKRW F12)         ")
    print("=======================================================")
    print(f"Time for 50 repeats:  {time_50:.1f}s")
    print(f"Time for 100 repeats: {time_100:.1f}s  (x{time_100/time_50:.2f})")
    print("-------------------------------------------------------")
    
    diffs = []
    for d in dates:
        s50 = dict_50.get(d, 0)
        s100 = dict_100.get(d, 0)
        diff = abs(s50 - s100)
        diffs.append(diff)
        print(f"Date: {d} | Score(50): {s50:5.1f} | Score(100): {s100:5.1f} | Diff: {diff:4.1f}")
        
    print("-------------------------------------------------------")
    print(f"Mean Absolute Error (Diff): {np.mean(diffs):.2f} points")
    print("=======================================================")
