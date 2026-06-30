#!/usr/bin/env python
# coding: utf-8
"""
50 vs 50 Validation (To test logical consistency)
Runs the validation engine with REPEAT=50 on 5 specific target dates and compares with SP500.csv
"""

import os
import sys
import warnings
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore')

FILENAME = 'datasets/^spx_d_1980.csv'
REPEAT = 50  # MATCHING THE ASSUMED PAST RUN
EPOCHS = 50
T_DURATION = 450
T_POS = 450
T_TD = 10
T_FUTURE = 50
n_futures = 50
n_steps = 6
LR = 0.001
BATCH_SIZE = 32

DEVICE = torch.device("cpu")
torch.set_num_threads(8) # Use more threads since we run sequentially for 5 items

def DataReader(): return pd.read_csv(FILENAME, index_col=0, parse_dates=True)

def to_float32_array(obj): return obj.replace('', np.nan).apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float32)

def init_data(test_date, stock):
    tst_date = datetime.strptime(test_date, "%Y-%m-%d")
    week = [g for n, g in stock.groupby(pd.Grouper(freq='W'))]
    df_date, df_open, df_close = [], [], []
    for d in week:
        if d.index.max() <= tst_date:
            if len(d) != 0:
                df_date.append(d.index.max())
                df_open.append(d['Open'][d.index.min()])
                df_close.append(d['Close'][d.index.max()])
    return pd.DataFrame({'Date': df_date, 'Open': df_open, 'Close': df_close}, index=df_date), len(df_date)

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
    return stock[['TGAP_R']].round(2), stock[['DDD', 'Close', 'Open', 'BGAP', 'TGAP', 'BGAP_R', 'TGAP_R']].round(2)

def split_sequences(sequences, n_steps, n_future):
    X, y = [], []
    for i in range(len(sequences)):
        end_ix = i + n_steps
        if end_ix > len(sequences) - 1 - n_future: break
        X.append(sequences[i:end_ix, :])
        y.append(sequences[end_ix + n_future, :])
    return np.array(X), np.array(y)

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

def multi_test(pred_np, model):
    model.eval()
    with torch.no_grad():
        pred_data = model(torch.from_numpy(pred_np).to(DEVICE)).detach().cpu().numpy()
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
    return 1

def run_one_date(T_DATE):
    SEED = 42
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    dl_gen = torch.Generator().manual_seed(SEED)
    
    stock, all_data_len = init_data(T_DATE, DataReader())
    if all_data_len < T_POS + T_TD + n_futures + 10: return None
    df, df1 = reform_data(stock)
    n_features = np.array(df).shape[1]
    dataset_all, real_value_all = to_float32_array(df), to_float32_array(df1)
    a_all, a_60, a_70, a_80 = 0, 0, 0, 0

    for _ in range(REPEAT):
        pos = max(0, min(T_POS, all_data_len - T_DURATION - T_TD))
        model = LSTM_model(n_steps, n_features).to(DEVICE)
        X, y = split_sequences(dataset_all[pos:pos + T_DURATION], n_steps, n_futures)
        
        model.train()
        loader = DataLoader(TensorDataset(torch.from_numpy(X).to(DEVICE), torch.from_numpy(y).to(DEVICE)), 
                            batch_size=BATCH_SIZE, shuffle=False, generator=dl_gen)
        optim = torch.optim.Adam(model.parameters(), lr=LR)
        loss_fn = nn.MSELoss()
        for _ in range(EPOCHS):
            for xb, yb in loader:
                optim.zero_grad(set_to_none=True)
                loss = loss_fn(model(xb), yb.float())
                loss.backward()
                optim.step()

        before_result, stock_count, skip_flag = 1, 1, 0
        t_s = t_f = 0
        pos += max(0, all_data_len - pos - T_DURATION - T_TD)

        for i in range(T_TD):
            end_ds = min(pos + T_DURATION, len(dataset_all))
            sel = dataset_all[pos:end_ds]
            if sel.shape[0] < n_steps: break
            pred = sel[-n_steps:, :n_features].reshape(1, n_steps, n_features).astype(np.float32)
            result = real_value_all[pos:min(pos + T_DURATION + 1, len(real_value_all))][-1]
            
            t_rel = float(np.nan_to_num(result[4], nan=0.0))
            t_pred = multi_test(pred, model)

            if skip_flag == 0:
                if (t_pred > 0 and t_rel > 0) or (t_pred < 0 and t_rel < 0):
                    t_s += 1
                    stock_count = check_result(before_result, stock_count, 1)
                    before_result = 1
                elif (t_pred < 0 and t_rel > 0) or (t_pred > 0 and t_rel < 0):
                    if before_result == 0: skip_flag = 1
                    t_f += 1
                    stock_count = check_result(before_result, stock_count, 0)
                    before_result = 0
            else:
                if (t_pred > 0 and t_rel > 0) or (t_pred < 0 and t_rel < 0): skip_flag = 0
            pos += 1

        s_rate = t_s / (t_s + t_f) if (t_s + t_f) > 0 else 0.0
        if s_rate >= 0.8: a_80 += 1
        elif 0.7 <= s_rate < 0.8: a_70 += 1
        elif 0.6 <= s_rate < 0.7: a_60 += 1
        a_all = a_80 + a_70 + a_60

    f_date = datetime.strptime(T_DATE, "%Y-%m-%d")
    return (f_date + timedelta(days=7 * n_futures)).strftime("%Y-%m-%d"), (a_all * 100) / REPEAT

if __name__ == "__main__":
    test_dates = [
        "2014-10-24",
        "2013-11-15",
        "2006-08-25",
        "2020-02-07",
        "2000-03-17"
    ]
    
    master_df = pd.read_csv('output/SP500.csv')
    master_df['Date'] = pd.to_datetime(master_df['Date']).dt.strftime("%Y-%m-%d")
    master_df.set_index('Date', inplace=True)
    
    print(f"--- 50 vs 50 VALIDATION TEST ---")
    print(f"Testing {len(test_dates)} dates with REPEAT=50 to check logical consistency with SP500.csv")
    
    for t_date in test_dates:
        print(f"\nProcessing T_DATE: {t_date}")
        res = run_one_date(t_date)
        if res:
            e_date, my_score_50 = res
            if e_date in master_df.index:
                csv_score_50 = master_df.loc[e_date, 'SP500_M1980_F6']
                print(f">> E_DATE: {e_date} | My 50-Ens Score: {my_score_50:.1f} | CSV 50-Ens Score: {csv_score_50:.1f}")
                print(f">> DIFFERENCE: {abs(my_score_50 - csv_score_50):.1f}")
            else:
                print(f">> E_DATE {e_date} not found in CSV.")
