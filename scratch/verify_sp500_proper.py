#!/usr/bin/env python
# coding: utf-8
"""
Proper Ensemble Stability Verification for SP500 (M1980_F6)
Samples exactly 5% of valid training dates, computes 100-ensemble, and strictly matches E_DATE with output/SP500.csv.
"""

import os
import sys
import time
import gc
import warnings
import random
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error
from scipy.stats import pearsonr

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from multiprocessing import Pool, set_start_method

warnings.filterwarnings('ignore')

FILENAME = 'datasets/^spx_d_1980.csv'
REPEAT = 100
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
torch.set_num_threads(1)

def DataReader():
    return pd.read_csv(FILENAME, index_col=0, parse_dates=True)

def to_float32_array(obj):
    tmp = obj.replace('', np.nan).apply(pd.to_numeric, errors='coerce')
    return tmp.to_numpy(dtype=np.float32)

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
    stock_week = pd.DataFrame({'Date': df_date, 'Open': df_open, 'Close': df_close}, index=df_date)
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
        if end_ix > len(sequences) - 1 - n_future: break
        X.append(sequences[i:end_ix, :])
        y.append(sequences[end_ix + n_future, :])
    return np.array(X), np.array(y)

def mk_train_data(dataset, pos, duration, n_steps, n_futures):
    return split_sequences(dataset[pos:pos + duration], n_steps, n_futures)

def mk_pred_result(dataset, real_value, pos, duration, n_steps, n_features):
    end_ds = min(pos + duration, len(dataset))
    end_rv = min(pos + duration + 1, len(real_value))
    sel_dataset = dataset[pos:end_ds]
    if sel_dataset.shape[0] < n_steps: return None, None
    pred = sel_dataset[-n_steps:, :n_features].reshape(1, n_steps, n_features).astype(np.float32)
    result = real_value[pos:end_rv][-1]
    return pred, result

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
    # Perfect determinism
    SEED = 42
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    dl_gen = torch.Generator()
    dl_gen.manual_seed(SEED)
    
    stock_all_local = DataReader()
    stock, all_data_len = init_data(T_DATE, stock_all_local)
    if all_data_len < T_POS + T_TD + n_futures + 10: return T_DATE, None, None

    df, df1 = reform_data(stock)
    n_features = np.array(df).shape[1]
    dataset_all = to_float32_array(df)
    real_value_all = to_float32_array(df1)
    a_all, a_60, a_70, a_80 = 0, 0, 0, 0

    for x in range(REPEAT):
        pos = max(0, min(T_POS, all_data_len - T_DURATION - T_TD))
        model = LSTM_model(n_steps, n_features).to(DEVICE)
        X, y = mk_train_data(dataset_all, pos, T_DURATION, n_steps, n_futures)
        
        model.train()
        ds = TensorDataset(torch.from_numpy(X).to(DEVICE), torch.from_numpy(y).to(DEVICE))
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False, generator=dl_gen)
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
        _warmup = all_data_len - pos - T_DURATION - T_TD
        if _warmup > 0: pos += _warmup

        for i in range(T_TD):
            pred, result = mk_pred_result(dataset_all, real_value_all, pos, T_DURATION, n_steps, n_features)
            if pred is None or result is None: break
            t_rel = float(np.nan_to_num(result[4], nan=0.0))
            t_pred = multi_test(pred, result, model)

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
        del model
        gc.collect()

    f_date = datetime.strptime(T_DATE, "%Y-%m-%d")
    E_DATE = (f_date + timedelta(days=7 * n_futures)).strftime("%Y-%m-%d")
    score = (a_all * 100) / REPEAT
    return T_DATE, E_DATE, score

if __name__ == "__main__":
    try: set_start_method("spawn")
    except RuntimeError: pass

    # 1. Fetch exact valid training dates directly from the data source to avoid mismatches
    stock_all = DataReader()
    start_dt = datetime.strptime('1995-01-01', "%Y-%m-%d")
    end_dt = datetime.strptime('2026-05-22', "%Y-%m-%d")
    stock_filt = stock_all[(stock_all.index >= start_dt) & (stock_all.index <= end_dt)]
    test1 = [g for n, g in stock_filt.groupby(pd.Grouper(freq='W'))]
    valid_tdates = [d.index.max().strftime("%Y-%m-%d") for d in test1 if len(d) > 0]
    
    # Check master CSV
    master_df = pd.read_csv('output/SP500.csv')
    master_df['Date'] = pd.to_datetime(master_df['Date']).dt.strftime("%Y-%m-%d")
    master_df.set_index('Date', inplace=True)
    
    # 2. Sample 5% (~ 75 dates) strictly
    np.random.seed(42)
    n_sample = max(10, int(len(valid_tdates) * 0.05))
    sampled_t_dates = np.random.choice(valid_tdates, n_sample, replace=False).tolist()
    
    print(f"Starting SP500 strict 5% Validation on {len(sampled_t_dates)} dates...")
    
    start_time = time.time()
    results_100 = []
    import multiprocessing
    num_cores = max(1, multiprocessing.cpu_count() - 2)
    
    with Pool(processes=num_cores) as pool:
        for res in pool.imap_unordered(run_one_date, sampled_t_dates):
            if res[1] is not None:
                results_100.append(res)
                print(f"[{len(results_100)}/{len(sampled_t_dates)}] T_DATE {res[0]} -> E_DATE {res[1]} | 100-Ens Score = {res[2]}")

    elapsed = time.time() - start_time
    print(f"\nSP500 100-Ensemble processing completed in {elapsed:.1f} seconds.")

    # 3. Exact matching comparison
    comparison = []
    for t_d, e_d, s_100 in results_100:
        if e_d in master_df.index:
            s_master = master_df.loc[e_d, 'SP500_M1980_F6']
            if not pd.isna(s_master):
                comparison.append({'Date': e_d, 'Score_Master': s_master, 'Score_Validation': s_100})
                
    comp_df = pd.DataFrame(comparison).set_index('Date').sort_index()
    if len(comp_df) == 0:
        print("Error: No matching dates found in SP500.csv for the generated E_DATEs.")
        sys.exit(1)
        
    mae = mean_absolute_error(comp_df['Score_Master'], comp_df['Score_Validation'])
    corr, p_val = pearsonr(comp_df['Score_Master'], comp_df['Score_Validation'])
    
    print("\n=========================================")
    print("   STRICT SP500 VALIDATION RESULTS")
    print("=========================================")
    print(f"Sample Size Evaluated : {len(comp_df)} (Exact Date Matches)")
    print(f"Mean Absolute Error   : {mae:.2f} points (out of 100)")
    print(f"Pearson Correlation   : {corr:.4f} (p-value: {p_val:.4e})")
    
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    ax1.scatter(comp_df['Score_Master'], comp_df['Score_Validation'], color='magenta', alpha=0.7, edgecolor='w', s=50)
    ax1.plot([0, 100], [0, 100], 'r--', lw=2, label='Perfect Match (y=x)')
    ax1.set_xlabel('Existing Score in SP500.csv', fontsize=12)
    ax1.set_ylabel('Validation Score (Newly Computed)', fontsize=12)
    ax1.set_title(f'SP500 Exact M1980_F6 Validation\n(MAE = {mae:.2f} / Corr = {corr:.4f})', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.2)
    
    comp_df['Error'] = comp_df['Score_Validation'] - comp_df['Score_Master']
    colors = ['lime' if abs(x) <= 2 else 'red' for x in comp_df['Error']]
    
    ax2.bar(comp_df.index, comp_df['Error'], color=colors, alpha=0.8, width=15)
    ax2.axhline(0, color='white', lw=1)
    ax2.set_title('Error Margin over Time', fontsize=14)
    ax2.grid(True, alpha=0.2)
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    out_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/SP500_Strict_Validation.png'
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nSaved strict validation chart to {out_path}")
