#!/usr/bin/env python
# coding: utf-8
"""
Ensemble Stability Verification (50 vs 100)
Validates the statistical stability of KOSPI M1980_F6 scores by computing a targeted 10% sample with 100 repeats.
"""

import os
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

# -----------------------------
# Config for 100-Ensemble
# -----------------------------
FILENAME = 'datasets/^kospi_d_1980.csv'
REPEAT = 100  # THE CORE CHANGE: 100 Ensembles for stability testing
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

# -----------------------------
# Helpers
# -----------------------------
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
        if end_ix > len(sequences) - 1 - n_future:
            break
        X.append(sequences[i:end_ix, :])
        y.append(sequences[end_ix + n_future, :])
    return np.array(X), np.array(y)

def mk_train_data(dataset, pos, duration, n_steps, n_futures):
    sel_dataset = dataset[pos:pos + duration]
    return split_sequences(sel_dataset, n_steps, n_futures)

def mk_pred_result(dataset, real_value, pos, duration, n_steps, n_features):
    end_ds = min(pos + duration, len(dataset))
    end_rv = min(pos + duration + 1, len(real_value))
    sel_dataset = dataset[pos:end_ds]
    if sel_dataset.shape[0] < n_steps: return None, None
    pred = sel_dataset[-n_steps:, :n_features].reshape(1, n_steps, n_features).astype(np.float32)
    result = real_value[pos:end_rv][-1]
    return pred, result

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
    return 1

def run_one_date(T_DATE):
    # Determinism
    SEED = 42
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    dl_gen = torch.Generator()
    dl_gen.manual_seed(SEED)
    
    stock_all_local = DataReader()
    stock, all_data_len = init_data(T_DATE, stock_all_local)
    
    if all_data_len < T_POS + T_TD + n_futures + 10: 
        return T_DATE, None

    df, df1 = reform_data(stock)
    n_features = np.array(df).shape[1]
    dataset_all = to_float32_array(df)
    real_value_all = to_float32_array(df1)

    a_all, a_60, a_70, a_80 = 0, 0, 0, 0

    for x in range(REPEAT):
        pos = T_POS
        duration = T_DURATION
        pos = max(0, min(pos, all_data_len - duration - T_TD))

        model = LSTM_model(n_steps=n_steps, n_features=n_features).to(DEVICE)
        X, y = mk_train_data(dataset_all, pos, duration, n_steps, n_futures)
        
        # Train
        model.train()
        X_t = torch.from_numpy(X).to(DEVICE)
        y_t = torch.from_numpy(y).to(DEVICE)
        ds = TensorDataset(X_t, y_t)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False, generator=dl_gen)
        optim = torch.optim.Adam(model.parameters(), lr=LR)
        loss_fn = nn.MSELoss()
        for _ in range(EPOCHS):
            for xb, yb in loader:
                optim.zero_grad(set_to_none=True)
                pred = model(xb)
                loss = loss_fn(pred, yb.float())
                loss.backward()
                optim.step()

        # Predict
        before_result = 1
        stock_count = 1
        skip_flag = 0
        t_s = t_f = t_p = 0

        _warmup = all_data_len - pos - duration - T_TD
        if _warmup > 0: pos += _warmup

        for i in range(T_TD):
            pred, result = mk_pred_result(dataset_all, real_value_all, pos, duration, n_steps, n_features)
            if pred is None or result is None: break
            
            b_rel = float(np.nan_to_num(result[3], nan=0.0))
            t_rel = float(np.nan_to_num(result[4], nan=0.0))
            t_pred = multi_test(pred, result, model)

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

    f_date = datetime.strptime(T_DATE, "%Y-%m-%d")
    E_DATE = (f_date + timedelta(days=7 * n_futures)).strftime("%Y-%m-%d")
    score = (a_all * 100) / REPEAT
    
    # Return both original training date and future projection date
    return T_DATE, E_DATE, score

if __name__ == "__main__":
    try: set_start_method("spawn")
    except RuntimeError: pass

    # 1. Load Existing 50-Ensemble KOSPI Data
    master_df = pd.read_csv('output/KOSPI.csv', index_col=0, parse_dates=True)
    if 'KOSPI_M1980_F6' not in master_df.columns:
        print("Error: Could not find KOSPI_M1980_F6 in KOSPI.csv")
        sys.exit(1)
        
    valid_dates = master_df.dropna(subset=['KOSPI_M1980_F6']).index
    
    if len(valid_dates) < 200:
        print(f"Error: Not enough valid historical data ({len(valid_dates)}).")
        sys.exit(1)
        
    # 2. Targeted Sampling (10% ~ 120 dates)
    # Include a concentrated sample around Jan 2024 and general Januaries
    target_months = valid_dates[(valid_dates.month == 1) | 
                                ((valid_dates.year == 2023) & (valid_dates.month >= 11)) |
                                ((valid_dates.year == 2024) & (valid_dates.month <= 3))]
    
    other_dates = valid_dates.difference(target_months)
    
    # Randomly pick ~50 from targeted error zones, and ~70 from others
    n_target = min(50, len(target_months))
    n_other = min(70, len(other_dates))
    
    np.random.seed(42)
    sampled_target = np.random.choice(target_months, n_target, replace=False)
    sampled_other = np.random.choice(other_dates, n_other, replace=False)
    
    all_samples = pd.DatetimeIndex(np.concatenate([sampled_target, sampled_other])).sort_values()
    
    # Shift backwards to get the training date (T_DATE) for the given projection E_DATE
    # KOSPI_M1980_F6 pushes the date 6 weeks into the future relative to the test date.
    # So if E_DATE is X, T_DATE is X - 6 weeks
    t_dates = [(d - timedelta(days=7 * 50)).strftime("%Y-%m-%d") for d in all_samples] # Note: The existing script used n_futures=50 but named it F6. We stick to the script's logic.
    
    print(f"Starting 100-Ensemble Validation on {len(t_dates)} Targeted Samples...")
    
    start_time = time.time()
    
    # Run Validation
    results_100 = []
    import multiprocessing
    num_cores = max(1, multiprocessing.cpu_count() - 2)
    
    with Pool(processes=num_cores) as pool:
        for res in pool.imap_unordered(run_one_date, t_dates):
            if res[1] is not None:
                results_100.append(res)
                print(f"[{len(results_100)}/{len(t_dates)}] Finished T_DATE {res[0]} -> E_DATE {res[1]} : Score 100-Ens = {res[2]:.1f}")
                
    elapsed = time.time() - start_time
    print(f"\n100-Ensemble processing completed in {elapsed:.1f} seconds.")
    
    # 3. Analyze and Compare (50 vs 100)
    df_100 = pd.DataFrame(results_100, columns=['T_Date', 'Date', 'Score_100'])
    df_100['Date'] = pd.to_datetime(df_100['Date'])
    df_100.set_index('Date', inplace=True)
    
    # Find nearest matching dates in master_df (since precise days might misalign slightly depending on weekends)
    comparison = []
    for d, row in df_100.iterrows():
        # Get nearest date in master
        idx = master_df.index.get_indexer([d], method='nearest')[0]
        nearest_d = master_df.index[idx]
        
        # Only compare if within 5 days
        if abs((nearest_d - d).days) <= 5:
            score_50 = master_df.loc[nearest_d, 'KOSPI_M1980_F6']
            score_100 = row['Score_100']
            if not pd.isna(score_50):
                comparison.append({'Date': d, 'Score_50': score_50, 'Score_100': score_100})
                
    comp_df = pd.DataFrame(comparison).set_index('Date').sort_index()
    
    if len(comp_df) == 0:
        print("Error: No matching dates found for comparison.")
        sys.exit(1)
        
    mae = mean_absolute_error(comp_df['Score_50'], comp_df['Score_100'])
    corr, p_val = pearsonr(comp_df['Score_50'], comp_df['Score_100'])
    
    print("\n=========================================")
    print("   STATISTICAL VALIDATION RESULTS")
    print("=========================================")
    print(f"Sample Size Evaluated : {len(comp_df)} (Targeting Jan/High-Error Zones)")
    print(f"Mean Absolute Error   : {mae:.2f} points (out of 100)")
    print(f"Pearson Correlation   : {corr:.4f} (p-value: {p_val:.4e})")
    
    if mae <= 5.0 and corr >= 0.90:
        print(">>> CONCLUSION: The 50-Ensemble system is STATISTICALLY STABLE. No need to rerun 100-Ensemble.")
    else:
        print(">>> CONCLUSION: High variance detected. Rerunning with 100-Ensemble might be necessary.")
        
    # 4. Plotting
    plt.style.use('dark_background')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Scatter Plot
    ax1.scatter(comp_df['Score_50'], comp_df['Score_100'], color='cyan', alpha=0.7, edgecolor='w', s=50)
    ax1.plot([0, 100], [0, 100], 'r--', lw=2, label='Perfect Match (y=x)')
    ax1.set_xlabel('Existing Score (50-Ensemble)', fontsize=12)
    ax1.set_ylabel('New Score (100-Ensemble)', fontsize=12)
    ax1.set_title(f'Score Consistency (MAE = {mae:.2f} / Corr = {corr:.3f})', fontsize=14)
    ax1.legend()
    ax1.grid(True, alpha=0.2)
    
    # Time Series difference
    comp_df['Error'] = comp_df['Score_100'] - comp_df['Score_50']
    colors = ['lime' if abs(x) <= 5 else 'red' for x in comp_df['Error']]
    
    ax2.bar(comp_df.index, comp_df['Error'], color=colors, alpha=0.8, width=15)
    ax2.axhline(0, color='white', lw=1)
    ax2.axhline(5, color='lime', linestyle=':', lw=2, label='+5 Error Threshold')
    ax2.axhline(-5, color='lime', linestyle=':', lw=2)
    ax2.set_title('Error Margin over Time (Focus on Jan 2024)', fontsize=14)
    ax2.legend()
    ax2.grid(True, alpha=0.2)
    
    plt.tight_layout()
    out_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/KOSPI_Ensemble_Stability.png'
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"\nSaved analysis chart to {out_path}")
