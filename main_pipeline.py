import os
import sys
import time
import gc
import subprocess
import warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import multiprocessing
from multiprocessing import Pool
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import yfinance as yf

warnings.filterwarnings('ignore')

# -----------------------------
# Configuration
# -----------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DIR = os.path.join(BASE_DIR, 'data', 'raw')
REBUILT_DIR = os.path.join(BASE_DIR, 'data', 'rebuilt')
PIPELINE_DIR = os.path.join(BASE_DIR, 'pipeline')
TOTAL_DIR = os.path.join(BASE_DIR, 'total', 'V17')

TICKERS = {
    'SP500': '^GSPC',
    'NASDAQ': '^IXIC',
    'KOSPI': '^KS11',
    'GOLD': 'GC=F',
    '10YUSB': '^TNX',
    'DX': 'DX-Y.NYB',
    'USDKRW': 'USDKRW=X',
    'USDJPY': 'USDJPY=X',
    'USDEUR': 'USDEUR=X',
    'WTI': 'CL=F'
}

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

# LSTM Training Configurations
EPOCHS = 50
BATCH_SIZE = 32
LR = 0.001
REPEAT = 100
FUTURE_WEEKS = 50
DEVICE = torch.device("cpu")

# -----------------------------
# Step 1: yfinance Update Functions
# -----------------------------
def compute_volatilities(df):
    if 'Close' not in df.columns or 'Open' not in df.columns:
        return df
        
    df = df.copy()
    close_returns = df['Close'].astype(float).pct_change()
    open_returns = df['Open'].astype(float).pct_change()
    
    df['VOL_4_Close'] = close_returns.rolling(window=20).std() * np.sqrt(252) * 100.0
    df['VOL_4_Open'] = open_returns.rolling(window=20).std() * np.sqrt(252) * 100.0
    
    df['VOL_12_Close'] = close_returns.rolling(window=60).std() * np.sqrt(252) * 100.0
    df['VOL_12_Open'] = open_returns.rolling(window=60).std() * np.sqrt(252) * 100.0
    
    df['VOL_4_Close'] = df['VOL_4_Close'].bfill().ffill()
    df['VOL_4_Open'] = df['VOL_4_Open'].bfill().ffill()
    df['VOL_12_Close'] = df['VOL_12_Close'].bfill().ffill()
    df['VOL_12_Open'] = df['VOL_12_Open'].bfill().ffill()
    
    return df

def update_all_raw_prices():
    print("\n==================================================")
    print("   STEP 1: DAILY PRICE & VOLATILITY UPDATE")
    print("==================================================")
    
    for asset, base_filename in ASSET_FILE_MAP.items():
        base_path = os.path.join(RAW_DIR, base_filename)
        
        # Decide whether to download or use local file
        if asset in ['DX', 'WTI', 'GOLD']:
            ticker = TICKERS[asset]
            print(f"Updating {asset} from yfinance (Ticker: {ticker})...")
            
            if os.path.exists(base_path):
                existing_df = pd.read_csv(base_path, index_col='Date', parse_dates=True).sort_index()
                last_date = existing_df.index.max()
                # Overlap by 5 days to handle weekend gap and incomplete daily closes
                start_date = (last_date - pd.Timedelta(days=5)).strftime('%Y-%m-%d')
            else:
                existing_df = pd.DataFrame()
                start_date = '1980-01-01'
                
            print(f"  -> Downloading from {start_date}...")
            new_df = yf.download(ticker, start=start_date)
            if new_df.empty:
                print(f"  -> No new prices found for {asset}.")
                continue
                
            if isinstance(new_df.columns, pd.MultiIndex):
                new_df.columns = new_df.columns.get_level_values(0)
                
            new_df = new_df[['Open', 'High', 'Low', 'Close', 'Volume']]
            new_df.index.name = 'Date'
            new_df.index = new_df.index.tz_localize(None) # Strip timezone
            
            # Merge and sort
            for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                if not existing_df.empty and col in existing_df.columns:
                    existing_df[col] = pd.to_numeric(existing_df[col], errors='coerce')
                new_df[col] = pd.to_numeric(new_df[col], errors='coerce')
                
            if not existing_df.empty:
                combined_df = new_df.combine_first(existing_df)
            else:
                combined_df = new_df
        else:
            print(f"Updating {asset} from local Stooq download ({base_path})...")
            if not os.path.exists(base_path):
                print(f"  -> [WARNING] Local base file {base_path} not found! Please place your Stooq download here.")
                continue
            
            combined_df = pd.read_csv(base_path, index_col='Date', parse_dates=True).sort_index()
            # Standardize columns to make sure they are numeric
            for col in ['Open', 'High', 'Low', 'Close', 'Volume']:
                if col in combined_df.columns:
                    combined_df[col] = pd.to_numeric(combined_df[col], errors='coerce')
            
        combined_df = combined_df.sort_index()
        combined_df = compute_volatilities(combined_df)
        
        # Save base daily file
        combined_df.to_csv(base_path)
        print(f"  -> Saved base file: {base_path} (Total rows: {len(combined_df)})")
        
        # Save M1980 slice (where applicable)
        if asset not in ['WTI', 'USDEUR']:
            slice_1980 = combined_df[combined_df.index >= '1980-01-01']
            slice_1980_path = os.path.join(RAW_DIR, base_filename.replace('_d.csv', '_d_1980.csv'))
            slice_1980.to_csv(slice_1980_path)
            print(f"  -> Updated 1980 slice: {slice_1980_path}")
            
        # Save M2000 slice
        slice_2000 = combined_df[combined_df.index >= '2000-01-01']
        slice_2000_path = os.path.join(RAW_DIR, base_filename.replace('_d.csv', '_d_2000.csv'))
        slice_2000.to_csv(slice_2000_path)
        print(f"  -> Updated 2000 slice: {slice_2000_path}")

# -----------------------------
# Step 2: LSTM Helper Functions
# -----------------------------
def to_float32_array(obj):
    if isinstance(obj, pd.DataFrame):
        tmp = obj.replace('', np.nan).apply(pd.to_numeric, errors='coerce')
        return tmp.to_numpy(dtype=np.float32)
    return np.asarray(obj).astype(np.float32, copy=False)

def init_data(test_date, stock):
    tst_date = datetime.strptime(test_date, "%Y-%m-%d")
    week = [g for n, g in stock.groupby(pd.Grouper(freq='W'))]
    df_date, df_open, df_close = [], [], []
    has_vol4 = 'VOL_4_Close' in stock.columns
    
    for d in week:
        if len(d) != 0 and d.index.max() <= tst_date:
            s_date, e_date = d.index.min(), d.index.max()
            df_date.append(e_date)
            df_open.append(d['Open'][s_date])
            df_close.append(d['Close'][e_date])
            if has_vol4:
                df_date.append(e_date) # Wait, logic parity
                
    # Re-build DataFrame week index
    df_date_uniq, df_open_uniq, df_close_uniq = [], [], []
    for d in week:
        if len(d) != 0 and d.index.max() <= tst_date:
            s_date, e_date = d.index.min(), d.index.max()
            df_date_uniq.append(e_date)
            df_open_uniq.append(d['Open'][s_date])
            df_close_uniq.append(d['Close'][e_date])
            
    stock_week = pd.DataFrame({'Date': df_date_uniq, 'Open': df_open_uniq, 'Close': df_close_uniq}, index=df_date_uniq)
    if has_vol4:
        df_vol4_open, df_vol4_close = [], []
        for d in week:
            if len(d) != 0 and d.index.max() <= tst_date:
                s_date, e_date = d.index.min(), d.index.max()
                df_vol4_open.append(d['VOL_4_Open'][s_date])
                df_vol4_close.append(d['VOL_4_Close'][e_date])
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

def run_one_lstm_date(args):
    t_date_str, raw_file, is_vol4, n_steps = args
    torch.set_num_threads(1)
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

def update_asset_lstm_predictions(asset):
    print(f"\nUpdating LSTM predictions for: {asset}...")
    rebuilt_path = os.path.join(REBUILT_DIR, f"{asset}.csv")
    if not os.path.exists(rebuilt_path):
        print(f"[ERROR] Rebuilt file not found: {rebuilt_path}")
        return
        
    rebuilt_df = pd.read_csv(rebuilt_path)
    rebuilt_df['ParsedDate'] = pd.to_datetime(rebuilt_df['Date'], errors='coerce')
    rebuilt_df = rebuilt_df.set_index('ParsedDate').sort_index()
    
    raw_filename = ASSET_FILE_MAP[asset]
    raw_path_base = os.path.join(RAW_DIR, raw_filename)
    raw_df = pd.read_csv(raw_path_base, index_col='Date', parse_dates=True).sort_index()
    
    # 1. Update Close prices for existing dates
    close_col = f"{asset}_Close"
    if close_col in rebuilt_df.columns:
        raw_week = raw_df.groupby(pd.Grouper(freq='W')).agg({'Close': 'last'})
        raw_week = raw_week.dropna(subset=['Close'])
        
        for idx in rebuilt_df.index:
            if idx <= raw_week.index.max():
                pos = raw_week.index.get_indexer([idx], method='nearest')[0]
                closest_date = raw_week.index[pos]
                if abs((closest_date - idx).days) <= 5:
                    rebuilt_df.loc[idx, close_col] = raw_week.loc[closest_date, 'Close']
        rebuilt_df[close_col] = rebuilt_df[close_col].ffill()
        print(f"  -> Close price updated up to {raw_week.index.max().strftime('%Y-%m-%d')}")
        
    # 2. Join VOL_12 if needed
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

    # 3. Identify missing dates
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
        return
        
    # Add empty rows for the new target dates
    for d in missing_raw_dates:
        future_date = d + timedelta(weeks=FUTURE_WEEKS)
        if future_date not in rebuilt_df.index:
            rebuilt_df.loc[future_date] = np.nan
            rebuilt_df.loc[future_date, 'Date'] = future_date.strftime('%Y-%m-%d')
    rebuilt_df = rebuilt_df.sort_index()

    # 4. Find model columns to update (Only F12 and F24 as requested to avoid heavy F6 computation)
    model_cols = [c for c in rebuilt_df.columns if ('_M1980_' in c or '_M2000_' in c) and ('_F12' in c or '_F24' in c)]
    
    tasks = []
    for col in model_cols:
        is_vol4 = 'VOL4' in col
        year = '1980' if 'M1980' in col else '2000'
        n_steps = 6 if '_F6' in col else (12 if '_F12' in col else 24)
        
        # Sliced raw daily file for this model
        raw_slice_file = raw_filename.replace('_d.csv', f'_d_{year}.csv')
        raw_slice_path = os.path.join(RAW_DIR, raw_slice_file)
        if not os.path.exists(raw_slice_path):
            raw_slice_path = os.path.join(RAW_DIR, raw_filename)
            
        for d in missing_raw_dates:
            future_date = d + timedelta(weeks=FUTURE_WEEKS)
            if pd.isna(rebuilt_df.loc[future_date, col]):
                tasks.append((d.strftime("%Y-%m-%d"), raw_slice_path, is_vol4, n_steps, col, future_date))

    print(f"  -> Slicing predictions tasks to run: {len(tasks)}")
    if len(tasks) == 0:
        rebuilt_df['Date'] = rebuilt_df.index.strftime('%Y-%m-%d')
        rebuilt_df.to_csv(rebuilt_path, index=False)
        return

    # Execute in multiprocessing Pool (Use 8 to target Performance cores on Apple Silicon Mac, avoiding slow Efficiency cores)
    num_cores = 8
    pool_tasks = [(t_date_str, raw_slice_path, is_vol4, n_steps) for t_date_str, raw_slice_path, is_vol4, n_steps, col, f_date in tasks]
    
    with Pool(processes=num_cores) as pool:
        results = pool.map(run_one_lstm_date, pool_tasks)
        
    for (t_date_str, raw_slice_path, is_vol4, n_steps, col, future_date), (_, score) in zip(tasks, results):
        if score is not None:
            rebuilt_df.loc[future_date, col] = score
            print(f"     [SAVED] {col} at {future_date.strftime('%Y-%m-%d')} -> {score:.1f}%")
            
    rebuilt_df['Date'] = rebuilt_df.index.strftime('%Y-%m-%d')
    rebuilt_df.to_csv(rebuilt_path, index=False)
    print(f"  -> Successfully updated and saved {asset}.csv")

def update_all_lstm_rebuilt_files():
    print("\n==================================================")
    print("   STEP 2: LSTM MODEL PREDICTIONS GENERATION")
    print("==================================================")
    # We run sequentially for all 10 assets
    for asset in ASSET_FILE_MAP.keys():
        update_asset_lstm_predictions(asset)

# -----------------------------
# Step 3: V16 Pipelines Executions
# -----------------------------
def run_v16_pipelines():
    print("\n==================================================")
    print("   STEP 3: RUNNING ASSET V16 PIPELINES")
    print("==================================================")
    
    for asset in ASSET_FILE_MAP.keys():
        asset_lower = asset.lower()
        asset_pipeline_dir = os.path.join(PIPELINE_DIR, asset_lower)
        print(f"\n>>> Running V16 pipeline for: {asset}...")
        
        # Check files inside the asset folder
        steps = [
            f"1_{asset_lower}_v16_backcasting.py",
            f"2_{asset_lower}_v16_features.py",
            f"3_{asset_lower}_v16_hybrid_primary.py",
            f"4_{asset_lower}_v16_meta_labeling.py",
            f"5_{asset_lower}_v16_evaluate.py"
        ]
        
        for step in steps:
            step_path = os.path.join(asset_pipeline_dir, step)
            if not os.path.exists(step_path):
                print(f"  [SKIP] Step not found: {step}")
                continue
                
            print(f"  Executing {step}...")
            # Set cwd to make sure relative outputs/ and models/ dirs are created locally inside pipeline/asset/
            res = subprocess.run([sys.executable, step], cwd=asset_pipeline_dir, capture_output=True, text=True)
            if res.returncode != 0:
                print(f"  [ERROR] Running {step}:")
                print(res.stderr)
                sys.exit(1)
                
    # Run pipeline/generate_v16_viewers.py
    generate_viewer_script = os.path.join(PIPELINE_DIR, 'generate_v16_viewers.py')
    if os.path.exists(generate_viewer_script):
        print(f"\nExecuting {generate_viewer_script}...")
        res = subprocess.run([sys.executable, 'generate_v16_viewers.py'], cwd=PIPELINE_DIR, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"  [ERROR] Running generate_v16_viewers.py:")
            print(res.stderr)
            sys.exit(1)

# -----------------------------
# Step 4: V17 Macro Execution
# -----------------------------
def run_v17_pipeline():
    print("\n==================================================")
    print("   STEP 4: RUNNING V17 MACRO CONVERGENCE PIPELINE")
    print("==================================================")
    
    run_v17_script = os.path.join(TOTAL_DIR, 'run_v17_pipeline.py')
    if os.path.exists(run_v17_script):
        print(f"Executing {run_v17_script}...")
        res = subprocess.run([sys.executable, 'run_v17_pipeline.py'], cwd=TOTAL_DIR, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"  [ERROR] Running run_v17_pipeline.py:")
            print(res.stderr)
            sys.exit(1)
        else:
            print(res.stdout)

# -----------------------------
# Main Runner
# -----------------------------
def main():
    start_time = time.time()
    
    # Step 1: yfinance Update
    update_all_raw_prices()
    
    # Step 2: LSTM Updates
    update_all_lstm_rebuilt_files()
    
    # Step 3: Run V16 Pipelines
    run_v16_pipelines()
    
    # Step 4: Run V17 Pipeline
    run_v17_pipeline()
    
    elapsed = time.time() - start_time
    print(f"\n🎉 INTEGRATED PIPELINE EXECUTION COMPLETED SUCCESSFULLY IN {elapsed/60.0:.2f} MINUTES!")

if __name__ == '__main__':
    # Set spawn method for multiprocessing safety
    try: multiprocessing.set_start_method("spawn")
    except RuntimeError: pass
    main()
