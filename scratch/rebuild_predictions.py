#!/usr/bin/env python
# coding: utf-8
import os
import sys
import time
import gc
import argparse
import warnings
import subprocess
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import multiprocessing
from multiprocessing import get_context
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore')

# -----------------------------
# Config (Parity with main_pipeline.py)
# -----------------------------
BASE_DIR = "/Users/jwlee/project/pred_model"
RAW_DIR = os.path.join(BASE_DIR, 'data', 'raw')
REBUILT_DIR = os.path.join(BASE_DIR, 'data', 'rebuilt')
CONTROL_FILE = os.path.join(BASE_DIR, 'rebuild_control.txt')

ASSET_FILE_MAP = {
    'SP500': '^spx_d.csv',
    'NASDAQ': '^ndq_d.csv',
    'KOSPI': '^kospi_d.csv',
    'GOLD': 'xauusd_d.csv',
    '10YUSB': '10yusy_b_d.csv',
    'DX': 'dx_d.csv',
    'USDKRW': 'usdkrw_d.csv',
    'USDJPY': 'usdjpy_d.csv',
    'USDEUR': 'usdeur_d.csv',
    'WTI': 'wti_d.csv'
}

EPOCHS = 50
BATCH_SIZE = 32
LR = 0.001
REPEAT = 100
FUTURE_WEEKS = 50
DEVICE = torch.device("cpu")

# -----------------------------
# Date standardization & Power source helpers
# -----------------------------
def load_and_standardize_csv(rebuilt_path):
    df = pd.read_csv(rebuilt_path)
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce').dt.strftime('%Y-%m-%d')
    df = df.set_index('Date').sort_index()
    df = df[df.index.notna()]
    # Drop any legacy F6 columns if present
    f6_cols = [c for c in df.columns if '_F6' in c or '_VOL4_F6' in c]
    if f6_cols:
        df = df.drop(columns=f6_cols)
    return df

def save_standardized_csv(df, rebuilt_path):
    df.to_csv(rebuilt_path, index=True, index_label='Date')

def get_current_power_source():
    """Queries macOS pmset to determine the current power source."""
    try:
        res = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True)
        if "AC Power" in res.stdout:
            return "AC"
        elif "Battery Power" in res.stdout:
            return "Battery"
    except Exception:
        pass
    return "AC"  # Fallback to AC power if query fails

def get_control_setting(control_file):
    """Reads the user control file to get manual override settings."""
    if not os.path.exists(control_file):
        try:
            with open(control_file, 'w') as f:
                f.write("auto\n")
        except Exception:
            pass
        return "auto", None
        
    try:
        with open(control_file, 'r') as f:
            content = f.read().strip().lower()
        if not content:
            return "auto", None
            
        if content == "pause":
            return "pause", None
        elif content in ("low", "battery"):
            return "low", None
        elif content in ("high", "ac"):
            return "high", None
        elif content == "auto":
            return "auto", None
        else:
            # Check if it is an integer core count
            try:
                cores = int(content)
                if cores > 0:
                    return "custom", cores
            except ValueError:
                pass
    except Exception:
        pass
    return "auto", None

# -----------------------------
# Core modeling functions (Parity)
# -----------------------------
def to_float32_array(obj):
    if isinstance(obj, pd.DataFrame):
        tmp = obj.replace('', np.nan).apply(pd.to_numeric, errors='coerce')
        return tmp.to_numpy(dtype=np.float32)
    return np.asarray(obj).astype(np.float32, copy=False)

def init_data(test_date, stock):
    tst_date = datetime.strptime(test_date, "%Y-%m-%d")
    week = [g for n, g in stock.groupby(pd.Grouper(freq='W'))]
    
    df_date_uniq, df_open_uniq, df_close_uniq = [], [], []
    for d in week:
        if len(d) != 0 and d.index.max() <= tst_date:
            s_date, e_date = d.index.min(), d.index.max()
            df_date_uniq.append(e_date)
            df_open_uniq.append(d['Open'][s_date])
            df_close_uniq.append(d['Close'][e_date])
            
    stock_week = pd.DataFrame({'Date': df_date_uniq, 'Open': df_open_uniq, 'Close': df_close_uniq}, index=df_date_uniq)
    stock_week = stock_week.astype(float, errors='ignore')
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

def run_one_lstm_date(args):
    # Unpack task info
    asset, col, t_date_str, future_date_str, raw_file, n_steps, repeats = args
    torch.set_num_threads(1)
    
    SEED = 42
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    import random
    random.seed(SEED)
    dl_gen = torch.Generator()
    dl_gen.manual_seed(SEED)

    try:
        stock_all_local = pd.read_csv(raw_file, index_col=0, parse_dates=True)
        stock, all_data_len = init_data(t_date_str, stock_all_local)
        
        if all_data_len < 450 + 10 + 1: 
            return asset, col, future_date_str, None
        
        df, df1 = reform_data(stock)
        n_features = np.array(df).shape[1]

        dataset_all = to_float32_array(df)
        real_value_all = to_float32_array(df1)
        
        a_all, a_60, a_70, a_80 = 0, 0, 0, 0
        
        for x in range(repeats):
            pos, duration, TD = _safe_pos_duration(450, 450, 10, all_data_len)
            if pos is None: return asset, col, future_date_str, None
                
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

        score = (a_all * 100) / repeats
        return asset, col, future_date_str, score
    except Exception as e:
        print(f"\n[ERROR] Failed to run {col} at {t_date_str}: {e}")
        return asset, col, future_date_str, None

# -----------------------------
# Main Runner
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="Rebuild LSTM predictions incrementally.")
    parser.add_argument('--assets', nargs='+', default=['SP500', 'KOSPI', 'USDKRW'], help='Assets to rebuild.')
    parser.add_argument('--columns', nargs='+', default=None, help='Specific columns to rebuild (e.g. SP500_M1980_F24).')
    parser.add_argument('--start-date', default='1995-01-01', help='Start date filter.')
    parser.add_argument('--end-date', default='2030-01-01', help='End date filter.')
    parser.add_argument('--clear', action='store_true', help='Clear existing predictions in target range before running.')
    parser.add_argument('--repeats', type=int, default=100, help='Number of repeats for each prediction model.')
    parser.add_argument('--cores', type=int, default=8, help='Number of parallel CPU cores to use on AC power.')
    parser.add_argument('--battery-cores', type=int, default=2, help='Number of parallel CPU cores to use on battery power.')
    args = parser.parse_args()

    print("\n==================================================")
    print("      LSTM PREDICTIONS INCREMENTAL REBUILDER")
    print("==================================================")
    print(f"Assets: {args.assets}")
    print(f"Columns: {args.columns}")
    print(f"Date Range: {args.start_date} to {args.end_date}")
    print(f"Clear existing: {args.clear}")
    print(f"Repeats: {args.repeats}")
    print(f"AC Cores: {args.cores} | Battery Cores: {args.battery_cores}")
    print(f"Control File: {CONTROL_FILE}")
    print("==================================================")

    # 1. Clear database prediction cells if requested
    for asset in args.assets:
        rebuilt_path = os.path.join(REBUILT_DIR, f"{asset}.csv")
        if not os.path.exists(rebuilt_path):
            print(f"[WARNING] Rebuilt database file does not exist: {rebuilt_path}")
            continue

        # Load and standardize dates on load
        df_rebuilt = load_and_standardize_csv(rebuilt_path)
        
        pred_cols = [c for c in df_rebuilt.columns if f"{asset}_" in c and ('_F12' in c or '_F24' in c)]
        if args.columns:
            pred_cols = [c for c in pred_cols if c in args.columns]
        
        if args.clear:
            mask = (df_rebuilt.index >= pd.to_datetime(args.start_date)) & (df_rebuilt.index <= pd.to_datetime(args.end_date))
            cleared_count = mask.sum()
            if cleared_count > 0:
                print(f"[{asset}] Clearing {cleared_count} rows in target range for columns {pred_cols}...")
                for col in pred_cols:
                    df_rebuilt.loc[mask, col] = np.nan
                # Save immediately after clearing
                save_standardized_csv(df_rebuilt, rebuilt_path)
                print(f"[{asset}] Database cleared and saved.")

    # 2. Identify missing prediction dates (NaN cells) within range
    tasks = []
    
    for asset in args.assets:
        rebuilt_path = os.path.join(REBUILT_DIR, f"{asset}.csv")
        if not os.path.exists(rebuilt_path):
            continue

        df_rebuilt = load_and_standardize_csv(rebuilt_path)

        raw_filename = ASSET_FILE_MAP[asset]
        raw_path_base = os.path.join(RAW_DIR, raw_filename)
        if not os.path.exists(raw_path_base):
            print(f"[ERROR] Raw price base file not found: {raw_path_base}")
            continue

        raw_df = pd.read_csv(raw_path_base, index_col='Date', parse_dates=True).sort_index()
        raw_week_dates = [g.index.max() for n, g in raw_df.groupby(pd.Grouper(freq='W')) if len(g) > 0]

        pred_cols = [c for c in df_rebuilt.columns if f"{asset}_" in c and ('_F12' in c or '_F24' in c)]
        if args.columns:
            pred_cols = [c for c in pred_cols if c in args.columns]

        for col in pred_cols:
            import re
            m = re.search(r'M(\d{4})', col)
            year = m.group(1) if m else '2000'
            n_steps = 12 if '_F12' in col else 24
            
            raw_slice_file = raw_filename.replace('_d.csv', f'_d_{year}.csv')
            raw_slice_path = os.path.join(RAW_DIR, raw_slice_file)
            if not os.path.exists(raw_slice_path):
                raw_slice_path = os.path.join(RAW_DIR, raw_filename)

            for d in raw_week_dates:
                future_date = d + timedelta(weeks=FUTURE_WEEKS)
                future_date_str = future_date.strftime("%Y-%m-%d")
                
                # Check date filters
                if future_date < pd.to_datetime(args.start_date) or future_date > pd.to_datetime(args.end_date):
                    continue

                if future_date_str in df_rebuilt.index:
                    current_val = df_rebuilt.loc[future_date_str, col]
                    if pd.isna(current_val):
                        tasks.append((
                            asset,
                            col,
                            d.strftime("%Y-%m-%d"),
                            future_date_str,
                            raw_slice_path,
                            n_steps,
                            args.repeats
                        ))
                else:
                    # Target date is not in rebuilt CSV, create row
                    df_rebuilt.loc[future_date_str] = np.nan
                    tasks.append((
                        asset,
                        col,
                        d.strftime("%Y-%m-%d"),
                        future_date_str,
                        raw_slice_path,
                        n_steps,
                        args.repeats
                    ))

        # Re-save to register any newly appended empty future rows and standardize
        save_standardized_csv(df_rebuilt, rebuilt_path)

    total_tasks = len(tasks)
    print(f"\nTotal tasks to execute: {total_tasks}")
    if total_tasks == 0:
        print("No missing predictions to rebuild. Done!")
        return

    # Initialize control file if missing
    get_control_setting(CONTROL_FILE)

    # 3. Setup Multiprocessing Pool & Execute with dynamic chunks
    print("Starting parallel execution with dynamic power scaling & manual controls...")
    print(f"Modify '{os.path.basename(CONTROL_FILE)}' to override settings (e.g. write 'low', 'auto', 'pause' or a core number like '4').")
    print("Press Ctrl+C at any time to halt. All completed tasks are saved instantly.")
    
    ctx = get_context("spawn")
    
    completed_count = 0
    start_time = time.time()
    
    # We load all DB DataFrames in memory to avoid reading files repeatedly
    db_dfs = {}
    for asset in args.assets:
        rebuilt_path = os.path.join(REBUILT_DIR, f"{asset}.csv")
        db_dfs[asset] = load_and_standardize_csv(rebuilt_path)

    task_idx = 0
    last_power = None
    
    try:
        while task_idx < total_tasks:
            # Query control file setting
            control_mode, custom_cores = get_control_setting(CONTROL_FILE)
            
            # Handle manual pause state
            while control_mode == "pause":
                print(f"\r[CONTROL] Pause requested in {os.path.basename(CONTROL_FILE)}. Sleeping for 10s...", end="", flush=True)
                time.sleep(10)
                control_mode, custom_cores = get_control_setting(CONTROL_FILE)
                if control_mode != "pause":
                    print("\n[CONTROL] Resume requested. Continuing...")
            
            # Determine core count
            if control_mode == "custom":
                current_cores = custom_cores
                power_label = f"Custom-{current_cores} cores"
            elif control_mode == "low":
                current_cores = args.battery_cores
                power_label = f"Manual-Low ({current_cores} cores)"
            elif control_mode == "high":
                current_cores = args.cores
                power_label = f"Manual-High ({current_cores} cores)"
            else:
                # auto mode: check hardware power source
                power_source = get_current_power_source()
                if power_source == "Battery":
                    current_cores = args.battery_cores
                    power_label = f"Battery Power Auto-Low ({current_cores} cores)"
                else:
                    current_cores = args.cores
                    power_label = f"AC Power Auto-High ({current_cores} cores)"

            if last_power != power_label:
                print(f"\n[POWER] Mode active: {power_label}")
                last_power = power_label

            # Slice the next chunk of tasks
            batch_tasks = tasks[task_idx:task_idx + current_cores]
            task_idx += len(batch_tasks)
            
            if len(batch_tasks) == 0:
                break
                
            # Process this batch using the current pool size
            with ctx.Pool(processes=current_cores) as pool:
                results = pool.map(run_one_lstm_date, batch_tasks)
                
            for res in results:
                asset, col, future_date_str, score = res
                completed_count += 1
                
                if score is not None:
                    df = db_dfs[asset]
                    df.loc[future_date_str, col] = score

                    # Instant Save
                    rebuilt_path = os.path.join(REBUILT_DIR, f"{asset}.csv")
                    save_standardized_csv(df, rebuilt_path)

                    elapsed = time.time() - start_time
                    avg_time = elapsed / completed_count
                    remaining = total_tasks - completed_count
                    eta_sec = avg_time * remaining
                    eta_str = str(timedelta(seconds=int(eta_sec)))
                    
                    print(f"[{completed_count}/{total_tasks}] [SAVED] {col} at {future_date_str} -> {score:.1f}% | Avg: {avg_time:.1f}s | ETA: {eta_str}")
                else:
                    print(f"[{completed_count}/{total_tasks}] [FAILED] {col} at {future_date_str}")
                    
    except KeyboardInterrupt:
        print("\n[HALT] KeyboardInterrupt detected. Terminating parallel processes cleanly...")
        print("All completed predictions have been safely saved to the databases.")
        sys.exit(0)

    print(f"\n🎉 REBUILD EXECUTION COMPLETED! Total processed: {completed_count}/{total_tasks} in {str(timedelta(seconds=int(time.time() - start_time)))}.")

if __name__ == '__main__':
    main()
