import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'
import sys
import time
import argparse
import numpy as np
import pandas as pd
import gc
import warnings
from datetime import datetime, timedelta
import multiprocessing
from multiprocessing import Pool, set_start_method
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore')

EPOCHS = 50
BATCH_SIZE = 32
LR = 0.001
REPEAT = 100

# Global vars for multiprocessing
TARGET_START_DATE = '1995-01-01'
TARGET_END_DATE = '2026-05-22'
FUTURE_WEEKS = 50

# FORCE CPU - MPS causes massive swap thrashing and memory leaks in multiprocessing
DEVICE = torch.device("cpu")

def to_float32_array(obj):
    if isinstance(obj, pd.DataFrame):
        tmp = obj.replace('', np.nan).apply(pd.to_numeric, errors='coerce')
        return tmp.to_numpy(dtype=np.float32)
    return np.asarray(obj).astype(np.float32, copy=False)

def init_data(test_date, stock):
    dateFormatter = "%Y-%m-%d"
    tst_date = datetime.strptime(test_date, dateFormatter)
    week = [g for n, g in stock.groupby(pd.Grouper(freq='W'))]
    df_date, df_open, df_close = [], [], []
    has_vol4 = 'VOL_4_Close' in stock.columns
    if has_vol4:
        df_vol4_open, df_vol4_close = [], []
        
    for d in week:
        if d.index.max() <= tst_date:
            if len(d) != 0:
                s_date, e_date = d.index.min(), d.index.max()
                df_date.append(e_date)
                df_open.append(d['Open'][s_date])
                df_close.append(d['Close'][e_date])
                if has_vol4:
                    df_vol4_open.append(d['VOL_4_Open'][s_date])
                    df_vol4_close.append(d['VOL_4_Close'][e_date])
                    
    stock_week = pd.DataFrame({'Date': df_date, 'Open': df_open, 'Close': df_close}, index=df_date)
    if has_vol4:
        stock_week['VOL_4_Open'] = df_vol4_open
        stock_week['VOL_4_Close'] = df_vol4_close
        
    stock_week = stock_week.astype(float, errors='ignore')
    return stock_week, len(stock_week)

def reform_data(stock, is_vol4=False):
    close_col = 'VOL_4_Close' if is_vol4 else 'Close'
    open_col = 'VOL_4_Open' if is_vol4 else 'Open'
    
    close, open_ = stock[close_col].astype(float), stock[open_col].astype(float)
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
    all_data1 = stock[['DDD', close_col, open_col, 'BGAP', 'TGAP', 'BGAP_R', 'TGAP_R']].round(2)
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
    pred = dataset[pos:end_ds][-n_steps:, :n_features].reshape(1, n_steps, n_features).astype(np.float32)
    result = real_value[pos:end_rv][-1]
    return pred, result

class LSTM_model(nn.Module):
    def __init__(self, n_steps, n_features):
        super().__init__()
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=100, num_layers=2, batch_first=True)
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

def train_model(model, X, y, dl_gen):
    model.train()
    X_t, y_t = torch.from_numpy(X).to(DEVICE), torch.from_numpy(y).to(DEVICE)
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=BATCH_SIZE, shuffle=False, generator=dl_gen)
    optim = torch.optim.Adam(model.parameters(), lr=LR, eps=1e-07)
    loss_fn = nn.MSELoss()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            optim.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb.float())
            loss.backward()
            optim.step()

def multi_test(pred_np, result_row, model):
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(pred_np).to(DEVICE)
        yhat = model(x)
    tdiff = float(yhat.cpu().numpy()[0][0])
    return 1 if tdiff > 0 else (-1 if tdiff < 0 else 0)

def check_result(b_result, s_count, t_result):
    if b_result == 1 and t_result == 1: s_count = max(1, s_count - 1)
    elif b_result == 1 and t_result == 0: s_count += 1
    elif b_result == 0 and t_result == 0: s_count += 1
    else: s_count = 1
    return s_count

def _safe_pos_duration(pos0, duration0, td0, n):
    duration = int(duration0)
    td = int(td0)
    pos = int(pos0)
    if n <= 0: return None, None, None
    duration = max(1, min(duration, n - 1))
    max_pos = n - duration - td
    if max_pos < 0:
        duration = n - td
        if duration <= 1: return None, None, None
        max_pos = n - duration - td
    pos = max(0, min(pos, max_pos))
    return pos, duration, td

def run_one_date(args):
    t_date_str, raw_file, is_vol4, n_steps = args
    SEED = 42
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    import random
    random.seed(SEED)
    dl_gen = torch.Generator()
    dl_gen.manual_seed(SEED)

    stock_all_local = pd.read_csv(raw_file, index_col=0, parse_dates=True)
    stock, all_data_len = init_data(t_date_str, stock_all_local)
    
    if all_data_len < 450 + 10 + 1: return t_date_str, None
    
    df, df1 = reform_data(stock, is_vol4=is_vol4)
    n_features = np.array(df).shape[1]

    dataset_all = to_float32_array(df)
    real_value_all = to_float32_array(df1)
    
    a_all, a_60, a_70, a_80 = 0, 0, 0, 0
    
    for x in range(REPEAT):
        pos, duration, TD = _safe_pos_duration(450, 450, 10, all_data_len)
        if pos is None: return t_date_str, None
            
        t_s = t_f = t_p = 0
        model = LSTM_model(n_steps=n_steps, n_features=n_features).to(DEVICE)
        X, y = mk_train_data(dataset_all, pos, duration, n_steps, 50) # T_FUTURE=50
        if X.shape[0] > 0:
            train_model(model, X, y, dl_gen)

        before_result = 1
        stock_count = 1
        skip_flag = 0

        _warmup = all_data_len - pos - duration - TD
        if _warmup > 0: pos += _warmup

        for i in range(TD):
            pred, result = mk_pred_result(dataset_all, real_value_all, pos, duration, n_steps, n_features)
            if pred is None or result is None: break
            
            b_rel = float(np.nan_to_num(result[3], nan=0.0))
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
    return t_date_str, score

if __name__ == "__main__":
    try: set_start_method("spawn")
    except RuntimeError: pass
        
    parser = argparse.ArgumentParser()
    parser.add_argument('--target_col', type=str, required=True, help="e.g. SP500_M1980_F6")
    parser.add_argument('--raw_file', type=str, required=True, help="Path to raw file e.g. ^spx_d_1980.csv")
    parser.add_argument('--master_csv', type=str, default='/Users/jwlee/project/pred_model/V3/models/SP500_rebuilt_50rep.csv')
    args = parser.parse_args()
    
    COL_PREFIX = args.target_col
    RAW_FILENAME = args.raw_file
    MASTER_FILENAME = args.master_csv
    IS_VOL4 = 'VOL4' in COL_PREFIX
    
    # Extract n_steps from COL_PREFIX (e.g., F6 -> 6, F12 -> 12)
    import re
    match = re.search(r'F(\d+)', COL_PREFIX)
    if match:
        N_STEPS = int(match.group(1))
    else:
        print("ERROR: Could not parse n_steps from COL_PREFIX. Defaulting to 6.")
        N_STEPS = 6
    
    num_cores = max(1, multiprocessing.cpu_count() - 2)
    print(f"Initializing {REPEAT}-Repeat Pure Engine | {COL_PREFIX} Generation (STRICT CPU MODE, n_steps={N_STEPS}, n_futures=50)")
    
    if not os.path.exists(MASTER_FILENAME):
        import shutil
        shutil.copyfile('/Users/jwlee/project/pred_model/V3/models/SP500.csv', MASTER_FILENAME)
        
    master_df = pd.read_csv(MASTER_FILENAME)
    master_df['ParsedDate'] = pd.to_datetime(master_df['Date'], format='%Y.%m.%d', errors='coerce')
    if master_df['ParsedDate'].isna().all():
        master_df['ParsedDate'] = pd.to_datetime(master_df['Date'], errors='coerce')
        
    master_df.set_index('ParsedDate', inplace=True)
    
    if COL_PREFIX not in master_df.columns:
        master_df[COL_PREFIX] = np.nan
        
    start_dt = pd.to_datetime(TARGET_START_DATE)
    end_dt = pd.to_datetime(TARGET_END_DATE)
    
    # ---------------------------------------------------------
    # NEW LOGIC: Derive target dates from RAW_FILENAME
    # ---------------------------------------------------------


    raw_df = pd.read_csv(RAW_FILENAME, index_col=0, parse_dates=True)
    raw_week = [g.index.max() for n, g in raw_df.groupby(pd.Grouper(freq='W')) if len(g) > 0]
    valid_dates_in_canvas = [d for d in raw_week if start_dt <= d <= end_dt]
    
    target_dates_str = []
    
    for d in valid_dates_in_canvas:
        future_date = d + timedelta(weeks=FUTURE_WEEKS)
        
        # Check if we can resume (already computed)
        if future_date in master_df.index and not pd.isna(master_df.loc[future_date, COL_PREFIX]):
            continue
            
        # If not exact match, check nearest within 5 days to avoid recomputing
        if future_date not in master_df.index and len(master_df) > 0:
            idx = master_df.index.get_indexer([future_date], method='nearest')[0]
            closest_date = master_df.index[idx]
            if abs((closest_date - future_date).days) <= 5:
                if not pd.isna(master_df.loc[closest_date, COL_PREFIX]):
                    continue
                    
        target_dates_str.append(d.strftime("%Y-%m-%d"))
        
    print(f"Targeting {len(target_dates_str)} dates to generate pure {COL_PREFIX}...")
    
    if len(target_dates_str) == 0:
        print("All dates are already computed. Exiting.")
        sys.exit(0)
        
    start_time = time.time()
    valid_count = 0
    
    tasks = [(d, RAW_FILENAME, IS_VOL4, N_STEPS) for d in target_dates_str]
    
    with Pool(processes=num_cores) as pool:
        for t_date_str, engine_score in pool.imap_unordered(run_one_date, tasks):
            if engine_score is None: continue
            
            try:
                master_df = pd.read_csv(MASTER_FILENAME)
                master_df['ParsedDate'] = pd.to_datetime(master_df['Date'], format='%Y.%m.%d', errors='coerce')
                if master_df['ParsedDate'].isna().all():
                    master_df['ParsedDate'] = pd.to_datetime(master_df['Date'], errors='coerce')
                master_df.set_index('ParsedDate', inplace=True)
                
                curr_date = pd.to_datetime(t_date_str)
                future_date = curr_date + timedelta(weeks=FUTURE_WEEKS)
                
                if future_date in master_df.index:
                    master_df.loc[future_date, COL_PREFIX] = engine_score
                else:
                    idx = master_df.index.get_indexer([future_date], method='nearest')[0]
                    closest_date = master_df.index[idx]
                    if abs((closest_date - future_date).days) <= 5:
                        master_df.loc[closest_date, COL_PREFIX] = engine_score
                    else:
                        # Append a new row if it's completely missing
                        master_df.loc[future_date] = np.nan
                        master_df.loc[future_date, COL_PREFIX] = engine_score
                        master_df.loc[future_date, 'Date'] = future_date.strftime('%Y-%m-%d')
                
                master_df = master_df.sort_index()
                save_df = master_df.reset_index(drop=True)
                save_df.to_csv(MASTER_FILENAME, index=False)
                
                valid_count += 1
                print(f"[{valid_count}/{len(target_dates_str)}] Date: {curr_date.strftime('%Y-%m-%d')} -> Predicted: {future_date.strftime('%Y-%m-%d')} | {COL_PREFIX}: {engine_score:.1f}")
            except Exception as e:
                print(f"Error saving for {t_date_str}: {e}")
                
    elapsed = time.time() - start_time
    print(f"Engine Run Completed in {elapsed:.2f} seconds.")
