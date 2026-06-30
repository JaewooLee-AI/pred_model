#!/usr/bin/env python
# coding: utf-8
"""
AutoMaster V1 Fast Engine (VOL_4 Target Version)
- Fully parameterized for YEAR (1980/2000) and FUTURE (6/12/24)
- Predicts 4-week volatility (VOL_4_Close / VOL_4_Open) instead of price.
- Writes results directly to output/USDKRW.csv
"""

import os
import sys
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

if len(sys.argv) != 3:
    print("Usage: python fast_VOL_4_master.py <YEAR> <FUTURE>")
    print("Example: python fast_VOL_4_master.py 1980 6")
    sys.exit(1)

YEAR = sys.argv[1]
FUTURE = int(sys.argv[2])

FILENAME = f'datasets/usdkrw_d_{YEAR}.csv'
COL_PREFIX = f'USDKRW_VOL4_M{YEAR}_F{FUTURE}'

REPEAT = 100
EPOCHS = 50
BATCH_SIZE = 32  
LR = 0.001

DEVICE = torch.device("cpu")
torch.set_num_threads(1) 

def DataReader(): return pd.read_csv(FILENAME, index_col=0, parse_dates=True)

def _safe_pos_duration(t_pos, t_duration, t_td, data_len):
    if data_len < (t_pos + t_td):
        return None, None, None
    duration = min(t_duration, data_len - t_td)
    pos = max(0, data_len - duration - t_td)
    return pos, duration, t_td

def to_float32_array(obj):
    tmp = obj.replace('', np.nan)
    tmp = tmp.apply(pd.to_numeric, errors='coerce')
    return tmp.to_numpy(dtype=np.float32)

def init_data(test_date, stock):
    dateFormatter = "%Y-%m-%d"
    tst_date = datetime.strptime(test_date, dateFormatter)
    week = [g for n, g in stock.groupby(pd.Grouper(freq='W'))]

    df_date, df_open, df_close = [], [], []
    for d in week:
        if d.index.max() <= tst_date:
            if len(d) != 0:
                df_date.append(d.index.max())
                df_open.append(d['VOL_4_Open'][d.index.min()])
                df_close.append(d['VOL_4_Close'][d.index.max()])

    stock_week = pd.DataFrame({'Date': df_date, 'Open': df_open, 'Close': df_close}, index=df_date)
    return stock_week, len(stock_week)

def reform_data(stock):
    # This is the core change: using VOL_4 for everything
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
    if duration <= 0 or pos < 0 or pos >= n_ds or pos >= n_rv: return None, None
    end_ds = min(pos + duration, n_ds)
    end_rv = min(pos + duration + 1, n_rv)
    if end_ds <= pos or end_rv <= pos: return None, None
    sel_dataset = dataset[pos:end_ds]
    if sel_dataset.shape[0] < n_steps: return None, None
    pred = sel_dataset[-n_steps:, :n_features].reshape(1, n_steps, n_features).astype(np.float32)
    result = real_value[pos:end_rv][-1]
    return pred, result

class LSTM_model(nn.Module):
    def __init__(self, n_steps, n_features):
        super(LSTM_model, self).__init__()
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

def train_model(model: nn.Module, X: np.ndarray, y: np.ndarray, dl_gen: torch.Generator):
    model.train()
    X_t = torch.from_numpy(X).to(DEVICE)
    y_t = torch.from_numpy(y).to(DEVICE)
    ds = TensorDataset(X_t, y_t)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False, num_workers=0, generator=dl_gen)

    optim = torch.optim.Adam(model.parameters(), lr=LR)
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
    if tdiff > 0: return 1
    elif tdiff < 0: return -1
    return 0

def check_result(b_result, s_count, t_result):
    if b_result == 1 and t_result == 1:
        if s_count > 1: s_count -= 1
    elif b_result == 1 and t_result == 0: s_count += 1
    elif b_result == 0 and t_result == 0: s_count += 1
    else: s_count = 1
    return s_count

def run_one_date(T_DATE):
    SEED = 42
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    import random
    random.seed(SEED)
    dl_gen = torch.Generator()
    dl_gen.manual_seed(SEED)

    stock_all_local = DataReader()
    stock, all_data_len = init_data(T_DATE, stock_all_local)
    
    # Needs sufficient data
    if all_data_len < 450 + 10 + FUTURE: return T_DATE, None
    
    df, df1 = reform_data(stock)
    n_features = np.array(df).shape[1]

    dataset_all = to_float32_array(df)
    real_value_all = to_float32_array(df1)
    
    a_all, a_60, a_70, a_80 = 0, 0, 0, 0
    
    for x in range(REPEAT):
        pos, duration, TD = _safe_pos_duration(450, 450, 10, all_data_len)
        if pos is None: return T_DATE, None
            
        t_s = t_f = t_p = 0
        model = LSTM_model(n_steps=6, n_features=n_features).to(DEVICE)
        X, y = mk_train_data(dataset_all, pos, duration, 6, FUTURE)
        train_model(model, X, y, dl_gen)

        before_result = 1
        stock_count = 1
        skip_flag = 0

        _warmup = all_data_len - pos - duration - TD
        if _warmup > 0: pos += _warmup

        for i in range(TD):
            pred, result = mk_pred_result(dataset_all, real_value_all, pos, duration, 6, n_features)
            if pred is None or result is None: break
            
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
                    if before_result == 0: skip_flag = 1
                    t_f += 1
                    stock_count = check_result(before_result, stock_count, 0)
                    before_result = 0
                elif t_pred > 0 and t_rel < 0:
                    if before_result == 0: skip_flag = 1
                    t_f += 1
                    stock_count = check_result(before_result, stock_count, 0)
                    before_result = 0
                else: t_p += 1
            else:
                t_p += 1
                if (t_pred > 0 and t_rel > 0) or (t_pred < 0 and t_rel < 0):
                    skip_flag = 0

            pos += 1
            
        s_rate = t_s / (t_s + t_f) if (t_s + t_f) > 0 else 0.0
        if s_rate >= 0.8: a_80 += 1
        elif 0.7 <= s_rate < 0.8: a_70 += 1
        elif 0.6 <= s_rate < 0.7: a_60 += 1
        a_all = a_80 + a_70 + a_60
        
        del model
        gc.collect()

    score = (a_all * 100) / REPEAT
    return T_DATE, score

if __name__ == "__main__":
    from multiprocessing import Pool, set_start_method
    import multiprocessing
    import csv
    
    try: set_start_method("spawn")
    except RuntimeError: pass
        
    num_cores = max(1, multiprocessing.cpu_count() - 2)
    print(f"Initializing AutoMaster VOL_4 Engine | YEAR: {YEAR} | FUTURE: {FUTURE}")
    
    master_df = pd.read_csv('output/USDKRW.csv', index_col=0, parse_dates=True)
    if COL_PREFIX not in master_df.columns:
        master_df[COL_PREFIX] = np.nan
        
    # Check which dates are already computed
    target_dates = []
    for d in master_df.index:
        if d.year >= int(YEAR):
            # Check if this date already has a valid prediction computed for its future target
            future_date = d + timedelta(days=7*FUTURE)
            if future_date in master_df.index and not pd.isna(master_df.loc[future_date, COL_PREFIX]):
                continue
            
            # Also check within 5 days just in case
            idx = master_df.index.get_indexer([future_date], method='nearest')[0]
            closest_date = master_df.index[idx]
            if abs((closest_date - future_date).days) <= 5 and not pd.isna(master_df.loc[closest_date, COL_PREFIX]):
                continue
                
            target_dates.append(d.strftime("%Y-%m-%d"))
    
    print(f"Targeting {len(target_dates)} dates for {COL_PREFIX} (skipped already computed ones)...")
    
    if len(target_dates) == 0:
        print("All dates are already computed. Exiting.")
        sys.exit(0)
        
    start_time = time.time()
    valid_count = 0
    
    # Use imap_unordered for real-time processing and saving
    with Pool(processes=num_cores) as pool:
        for t_date, engine_score in pool.imap_unordered(run_one_date, target_dates):
            if engine_score is None: continue
            
            # Map back to master_df and save immediately
            try:
                # Re-load to avoid overwriting issues from concurrent processes if we were parallelizing the write
                # But since imap_unordered yields to the main process sequentially, this is thread-safe for the file
                master_df = pd.read_csv('output/USDKRW.csv', index_col=0, parse_dates=True)
                if COL_PREFIX not in master_df.columns: master_df[COL_PREFIX] = np.nan
                
                future_date = pd.to_datetime(t_date) + timedelta(days=7*FUTURE)
                if future_date in master_df.index:
                    master_df.loc[future_date, COL_PREFIX] = engine_score
                else:
                    idx = master_df.index.get_indexer([future_date], method='nearest')[0]
                    closest_date = master_df.index[idx]
                    if abs((closest_date - future_date).days) <= 5:
                        master_df.loc[closest_date, COL_PREFIX] = engine_score
                
                master_df.to_csv('output/USDKRW.csv')
                valid_count += 1
                
                # Print progress
                print(f"[{valid_count}/{len(target_dates)}] Saved {t_date} -> Score: {engine_score:.1f}")
            except Exception as e:
                print(f"Error saving {t_date}: {e}")
                
    elapsed = time.time() - start_time
    print(f"Engine Run Completed in {elapsed:.2f} seconds.")
    print(f"Successfully updated {valid_count} rows in output/USDKRW.csv with {COL_PREFIX}")
