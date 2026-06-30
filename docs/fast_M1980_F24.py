#!/usr/bin/env python
# coding: utf-8
"""PyTorch(MPS) port of MODEL_GPU_F24_v2_multiprocess.py

Key parity points vs TensorFlow version
- LSTM(100, return_sequences=True) + LSTM(100)  -> nn.LSTM(hidden_size=100, num_layers=2, batch_first=True)
- Dense(n_features, dtype=float32)              -> nn.Linear(100, n_features) with float32 weights and float32 output
- model.fit(..., shuffle=False)                 -> DataLoader(..., shuffle=False)

Notes for Apple Silicon (M1~M4)
- Uses MPS if available: device = 'mps'
- Uses autocast mixed precision on MPS (float16) for speed, while keeping final output float32 for numeric fidelity.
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
# Config (same as original)
# -----------------------------
# START_DATE = '1995-01-01'
# END_DATE = '2025-01-03'
# START_DATE = '2007-01-01'
# END_DATE = '2026-02-27'
# START_DATE = '2026-01-09'
# END_DATE = '2026-03-20'

START_DATE = '2026-03-20'
END_DATE = '2026-05-22'

FILENAME = '^spx_d_1980.csv'
# FILENAME = '../datasets/^ndq_d_1980.csv'
# FILENAME = '../datasets/^kospi_d_1980.csv'
# FILENAME = '../datasets/xauusd_d_1980.csv'
# FILENAME = '../datasets/dx_d_1980.csv'
# FILENAME = '../datasets/usdkrw_d_1980.csv'
# FILENAME = '../datasets/usdjpy_d_1980.csv'
# FILENAME = '../datasets/10yusy_b_d_1980.csv'

# FILENAME = '../datasets/wti_d_1980.csv'
# FILENAME = '../datasets/wti1_d.csv'

REPEAT = 100
EPOCHS = 50
T_DURATION = 450
T_POS = 450
T_TERM = 0
T_TD = 10
T_RATE = 0.60
T_FUTURE = 50

T_VER = "F24"
n_futures = T_FUTURE
n_steps = 24  # F24 mode

# Training hyperparams (from original)
LR = 0.001
BATCH_SIZE = 32

# -----------------------------
# Modes: speed vs reproducibility
# -----------------------------
# Set TORCH_MODE=repro for maximum reproducibility (slower).
# Default is speed.
TORCH_MODE = os.environ.get("TORCH_MODE", "speed").strip().lower()
REPRO_MODE = TORCH_MODE in ("repro", "reproducible", "deterministic")

# Seed (can override with SEED env var)
SEED = int(os.environ.get("SEED", "42"))
import random
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Make PyTorch as deterministic as possible.
# Note: MPS is not guaranteed fully deterministic; this still improves run-to-run stability.
if REPRO_MODE:
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass
    if torch.cuda.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    # Prefer stable float32 math
    try:
        torch.set_float32_matmul_precision("high")
    except Exception:
        pass

# DataLoader RNG (keeps ordering / shuffling deterministic if ever enabled)
DL_GEN = torch.Generator()
DL_GEN.manual_seed(SEED)

# -----------------------------
# Device / mixed precision

# -----------------------------
# NOTE (macOS / MPS + multiprocessing):
# - Using MPS inside spawned child processes can crash with fatal MPS assertions on some shapes/workloads.
# - If you still want MPS in child processes, set environment variable:
#     ALLOW_MPS_CHILD=1
# - If you see MPS assertion crashes, try serializing GPU work with:
#     SERIALIZE_MPS=1
#   (this keeps multiprocessing for orchestration but ensures only one child uses MPS at a time).
ALLOW_MPS_CHILD = os.environ.get("ALLOW_MPS_CHILD", "0") == "1"
SERIALIZE_MPS = os.environ.get("SERIALIZE_MPS", "0") == "1"

def get_device():
    import multiprocessing as mp
    # Default: main process uses MPS if available; child processes use CPU unless explicitly allowed.
    if mp.current_process().name != "MainProcess" and not ALLOW_MPS_CHILD:
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

DEVICE = get_device()
USE_AUTOCAST = (DEVICE == "mps") and (not REPRO_MODE)

# print(f"[INFO] TORCH_MODE={TORCH_MODE} (REPRO_MODE={REPRO_MODE})  SEED={SEED}")
# print(f"[INFO] DEVICE={DEVICE}  BATCH_SIZE={BATCH_SIZE}  USE_AUTOCAST={USE_AUTOCAST}")

# Keep MPS in float32 for stability
USE_AUTOCAST = (DEVICE.type == "cuda") and (not REPRO_MODE)
AUTOCAST_DTYPE = torch.float16  # only used when USE_AUTOCAST=True (CUDA)
# -----------------------------
# Helpers (ported)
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
    """Safely convert DataFrame/Series/array-like to float32 numpy array.
    - Coerces '' and non-numeric strings to NaN
    - Returns np.float32 array
    """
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
    """Add gap-related features.

    NOTE: Original TensorFlow-era code used Series[i] indexing which breaks when the
    DataFrame has a DatetimeIndex (pandas interprets Series[i] as label-based).
    This version is index-safe and much faster (vectorized).
    """
    # Ensure required columns exist
    if 'Close' not in stock.columns or 'Open' not in stock.columns:
        raise KeyError("reform_data() requires 'Close' and 'Open' columns")

    close = stock['Close'].astype(float)
    open_ = stock['Open'].astype(float)

    # Vectorized gaps (position/index agnostic)
    bgap = close.diff()
    tgap = close - open_
    bgap_r = bgap / close.shift(1)
    tgap_r = tgap / open_

    # Assign using .loc to avoid chained assignment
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

# -----------------------------
# Model (ported)
# -----------------------------
# 기존 LSTM_model 클래스를 아래 내용으로 통째로 교체하세요
class LSTM_model(nn.Module):
    def __init__(self, n_steps, n_features):
        super(LSTM_model, self).__init__()
        # 2층 LSTM 구조 (TF의 Stacked LSTM과 대응)
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=100, num_layers=2, batch_first=True)
        self.fc = nn.Linear(100, n_features)
        
        # [핵심] TensorFlow(Keras) 스타일 초기화 로직
        for name, param in self.named_parameters():
            if 'weight_ih' in name:
                nn.init.xavier_uniform_(param.data) # Keras의 glorot_uniform 대응
            elif 'weight_hh' in name:
                nn.init.orthogonal_(param.data)
            elif 'bias' in name:
                nn.init.zeros_(param.data)
                # Forget gate bias를 1.0으로 설정 (Keras의 unit_forget_bias=True 대응)
                # n//4:n//2 영역이 LSTM의 forget gate bias 구간입니다.
                n = param.size(0)
                param.data[n//4:n//2].fill_(0.5)
        
        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x):
        # x shape: (batch, n_steps, n_features)
        out, _ = self.lstm(x)
        # 마지막 타임스텝의 출력만 사용 (TF의 Dense 레이어 동작 방식과 일치)
        out = self.fc(out[:, -1, :])
        return out

def train_model(model: nn.Module, X: np.ndarray, y: np.ndarray):
    model.train()

    X_t = torch.from_numpy(X).to(DEVICE)
    y_t = torch.from_numpy(y).to(DEVICE)

    ds = TensorDataset(X_t, y_t)
    # TensorFlow model.fit(..., shuffle=False) parity:
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, drop_last=False, num_workers=0, generator=DL_GEN)

    optim = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()

    for _ in range(EPOCHS):
        for xb, yb in loader:
            optim.zero_grad(set_to_none=True)

            # MPS workaround: avoid GEMV path that can crash on some shapes when batch==1
            if DEVICE.type == "mps" and xb.shape[0] == 1:
                xb = xb.repeat(2, 1, 1)
                yb = yb.repeat(2, 1)
            if USE_AUTOCAST:
                with torch.autocast(device_type=DEVICE.type, dtype=AUTOCAST_DTYPE):
                    pred = model(xb)
                    loss = loss_fn(pred, yb.float())
            else:
                pred = model(xb)
                loss = loss_fn(pred, yb.float())
            loss.backward()
            optim.step()

def multi_test(pred_np: np.ndarray, result_row, model: nn.Module):
    """Equivalent of TF multi_test() but simplified: one forward pass, sign vote."""
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(pred_np).to(DEVICE)
        # MPS workaround: avoid GEMV crash when batch==1
        if DEVICE.type == "mps" and x.shape[0] == 1:
            x = x.repeat(2, 1, 1)
        if USE_AUTOCAST:
            with torch.autocast(device_type=DEVICE.type, dtype=AUTOCAST_DTYPE):
                yhat = model(x)  # float32 output due to fc float()
        else:
            yhat = model(x)
        if DEVICE.type == "mps" and yhat.shape[0] > 1:
            yhat = yhat[:1]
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
# Main logic (ported)
# -----------------------------
stock_all = DataReader()

# build date list
test_list = rangelist(START_DATE, END_DATE)
test1 = [g for n, g in test_list.groupby(pd.Grouper(freq='W'))]
pred_date = []
for d in test1:
    if len(d) != 0:
        e_date = d.index.max()
        pred_date.append(e_date.strftime("%Y-%m-%d"))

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
    torch.set_num_threads(1) # Disable internal PyTorch threads to avoid CPU contention
    # [재현성 확보] 모델의 난수 시드 고정
    SEED = 42
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(SEED)
        
    stock, all_data_len = init_data(T_DATE, stock_all)
    df, df1 = reform_data(stock)
    n_features = np.array(df).shape[1]

    a_all, a_60, a_70, a_80 = 0, 0, 0, 0
    open_price = stock['Open'][T_DATE]
    close_price = stock['Close'][T_DATE]

    dataset_all = to_float32_array(df)
    real_value_all = to_float32_array(df1)

    for x in range(REPEAT):
        pos, duration, TD = _safe_pos_duration(T_POS, T_DURATION, T_TD, all_data_len)
        if pos is None:
            return

        t_rcal = t_rput = t_tcal = t_tput = 0
        t_s = t_f = t_p = 0
        t_v1 = t_v2 = 0
        t_sc = t_sp = t_fc = t_fp = 0

        # Rebuild model each repeat (as TF code did)
#         model = LSTMModel(n_features=n_features).to(DEVICE)
        model = LSTM_model(n_steps=n_steps, n_features=n_features).to(DEVICE)
        
        # [수정] Adam eps를 TF 기본값인 1e-07로 설정
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-07)
        criterion = nn.MSELoss()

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
        s_gain = (t_v1 + t_v2) / (t_s + t_f) if (t_s + t_f) > 0 else 0.0

        if s_rate >= 0.8:
            a_80 += 1
        elif 0.7 <= s_rate < 0.8:
            a_70 += 1
        elif 0.6 <= s_rate < 0.7:
            a_60 += 1

        a_all = a_80 + a_70 + a_60

        f_date = datetime.strptime(T_DATE, "%Y-%m-%d")
        end_date = f_date + timedelta(days=7 * n_futures)
        E_DATE = end_date.strftime("%Y-%m-%d")

        # match original final print
        if x == (REPEAT - 1):
            print("%s, %d, %s, %s, %3.2f, %3.2f, %3.2f, %3.2f, %d, %d, %d, %d, %3.2f" %
                  (T_VER, x, E_DATE, T_DATE, open_price, close_price, t_rel, b_rel,
                   a_all, a_60, a_70, a_80, (a_all * 100) / (x + 1)))

        # cleanup
        del model, X, y, pred, result
        if DEVICE.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()

if __name__ == "__main__":
    from multiprocessing import Pool, set_start_method
    try:
        set_start_method("spawn")
    except RuntimeError:
        pass
        
    print(f"Total dates to process: {len(pred_date)}")
    with Pool(processes=8) as pool:
        pool.map(run_one_date, pred_date[-10:])
