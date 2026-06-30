import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
os.environ['NUMEXPR_NUM_THREADS'] = '1'

import sys
import time
import gc
import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import multiprocessing
from multiprocessing import Pool
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore')

# Training Hyperparameters
EPOCHS = 50
BATCH_SIZE = 32
LR = 0.001
REPEAT = 50
FUTURE_WEEKS = 50

# CPU-only for subprocesses to avoid MPS threading crashes in parallel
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
        if len(d) != 0 and d.index.max() <= tst_date:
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
    
    close = stock[close_col].astype(float)
    open_ = stock[open_col].astype(float)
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
    
    if all_data_len < 450 + 10 + 1: 
        return t_date_str, None
    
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
        X, y = mk_train_data(dataset_all, pos, duration, n_steps, FUTURE_WEEKS)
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

def update_asset(asset, raw_filename, rebuilt_path, raw_dir):
    print(f"\n==================================================")
    print(f"   LSTM UPDATE: {asset}")
    print(f"==================================================")
    
    # 1. Load data
    rebuilt_df = pd.read_csv(rebuilt_path)
    rebuilt_df['ParsedDate'] = pd.to_datetime(rebuilt_df['Date'], errors='coerce')
    rebuilt_df = rebuilt_df.set_index('ParsedDate').sort_index()
    
    raw_path_base = os.path.join(raw_dir, raw_filename.replace('_1980.csv', '.csv').replace('_2000.csv', '.csv'))
    if not os.path.exists(raw_path_base):
        raw_path_base = os.path.join(raw_dir, raw_filename)
        
    raw_df = pd.read_csv(raw_path_base, index_col='Date', parse_dates=True).sort_index()
    
    # Fill close price for existing dates
    close_col = f"{asset}_Close"
    if close_col in rebuilt_df.columns:
        # Group raw data by week to match
        raw_week = raw_df.groupby(pd.Grouper(freq='W')).agg({'Close': 'last', 'Open': 'first'})
        raw_week = raw_week.dropna(subset=['Close'])
        
        for idx in rebuilt_df.index:
            if idx <= raw_week.index.max():
                # Find closest index in raw_week
                pos = raw_week.index.get_indexer([idx], method='nearest')[0]
                closest_date = raw_week.index[pos]
                if abs((closest_date - idx).days) <= 5:
                    rebuilt_df.loc[idx, close_col] = raw_week.loc[closest_date, 'Close']
        rebuilt_df[close_col] = rebuilt_df[close_col].ffill()
        print(f"  -> Close price updated up to {raw_week.index.max().strftime('%Y-%m-%d')}")
        
    # Join VOL_12 if needed
    vol_col = f"{asset}_VOL_12"
    if vol_col in rebuilt_df.columns:
        if 'VOL_12_Close' in raw_df.columns:
            raw_vol = raw_df[['VOL_12_Close']].dropna()
            for idx in rebuilt_df.index:
                if idx in raw_vol.index:
                    rebuilt_df.loc[idx, vol_col] = raw_vol.loc[idx, 'VOL_12_Close']
                else:
                    pos = raw_vol.index.get_indexer([idx], method='nearest')[0]
                    closest_date = raw_vol.index[pos]
                    if abs((closest_date - idx).days) <= 5:
                        rebuilt_df.loc[idx, vol_col] = raw_vol.loc[closest_date, 'VOL_12_Close']
            rebuilt_df[vol_col] = rebuilt_df[vol_col].ffill()
            print(f"  -> {vol_col} updated.")

    # 2. Identify missing dates
    raw_week_dates = [g.index.max() for n, g in raw_df.groupby(pd.Grouper(freq='W')) if len(g) > 0]
    max_rebuilt_date = rebuilt_df.index.max()
    
    missing_raw_dates = []
    for d in raw_week_dates:
        future_date = d + timedelta(weeks=FUTURE_WEEKS)
        if future_date > max_rebuilt_date:
            missing_raw_dates.append(d)
            
    print(f"  -> Found {len(missing_raw_dates)} raw dates whose future predictions are missing.")
    if len(missing_raw_dates) == 0:
        # Save close updates
        rebuilt_df['Date'] = rebuilt_df.index.strftime('%Y-%m-%d')
        rebuilt_df.to_csv(rebuilt_path, index=False)
        print("  -> No missing dates to compute. Saved close updates.")
        return
        
    # Add empty rows for the new target dates
    for d in missing_raw_dates:
        future_date = d + timedelta(weeks=FUTURE_WEEKS)
        if future_date not in rebuilt_df.index:
            rebuilt_df.loc[future_date] = np.nan
            rebuilt_df.loc[future_date, 'Date'] = future_date.strftime('%Y-%m-%d')
    rebuilt_df = rebuilt_df.sort_index()

    # 3. Find model columns
    model_cols = [c for c in rebuilt_df.columns if '_M1980_' in c or '_M2000_' in c]
    print(f"  -> Model columns to update: {model_cols}")

    tasks = []
    for col in model_cols:
        is_vol4 = 'VOL4' in col
        year = '1980' if 'M1980' in col else '2000'
        n_steps = 6 if '_F6' in col else (12 if '_F12' in col else 24)
        
        # Sliced raw daily file for this model
        raw_slice_file = raw_filename.replace('_1980.csv', f'_{year}.csv').replace('_2000.csv', f'_{year}.csv')
        raw_slice_path = os.path.join(raw_dir, raw_slice_file)
        if not os.path.exists(raw_slice_path):
            raw_slice_path = os.path.join(raw_dir, raw_filename)
            
        for d in missing_raw_dates:
            future_date = d + timedelta(weeks=FUTURE_WEEKS)
            # Check if this cell is NaN
            if pd.isna(rebuilt_df.loc[future_date, col]):
                tasks.append((d.strftime("%Y-%m-%d"), raw_slice_path, is_vol4, n_steps, col, future_date))

    print(f"  -> Total prediction tasks to execute: {len(tasks)}")
    if len(tasks) == 0:
        rebuilt_df['Date'] = rebuilt_df.index.strftime('%Y-%m-%d')
        rebuilt_df.to_csv(rebuilt_path, index=False)
        return

    # Execute in multiprocessing
    num_cores = max(1, multiprocessing.cpu_count() - 2)
    print(f"  -> Running Pool with {num_cores} workers...")
    
    # We map run_one_date by passing args. The pool task takes (t_date_str, raw_slice_path, is_vol4, n_steps)
    pool_tasks = [(t_date_str, raw_slice_path, is_vol4, n_steps) for t_date_str, raw_slice_path, is_vol4, n_steps, col, f_date in tasks]
    
    start_time = time.time()
    with Pool(processes=num_cores) as pool:
        results = pool.map(run_one_date, pool_tasks)
        
    # Map results back to dataframe
    for (t_date_str, raw_slice_path, is_vol4, n_steps, col, future_date), (_, score) in zip(tasks, results):
        if score is not None:
            rebuilt_df.loc[future_date, col] = score
            print(f"     [SAVED] {col} at {future_date.strftime('%Y-%m-%d')} -> {score:.1f}%")
            
    rebuilt_df['Date'] = rebuilt_df.index.strftime('%Y-%m-%d')
    rebuilt_df.to_csv(rebuilt_path, index=False)
    print(f"  -> Successfully saved updated data to {rebuilt_path}")
    print(f"  -> Elapsed time: {time.time() - start_time:.2f} seconds")

if __name__ == '__main__':
    # Test script running on USDEUR (fewest columns and quick to run)
    raw_dir = '/Users/jwlee/project/pred_model/data/raw'
    rebuilt_dir = '/Users/jwlee/project/pred_model/data/rebuilt'
    
    # Just run on USDEUR for testing
    update_asset('USDEUR', 'usdeur_d_2000.csv', os.path.join(rebuilt_dir, 'USDEUR.csv'), raw_dir)
