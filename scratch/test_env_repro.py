import os
import time
import gc
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def run_test(version, device_name, torch_mode, test_date):
    print(f"\n=====================================")
    print(f"Running M1980_{version} on {device_name} (TORCH_MODE={torch_mode})")
    print(f"=====================================")
    
    device = torch.device(device_name)
    
    REPEAT = 100
    EPOCHS = 50
    T_DURATION = 450
    T_POS = 450
    T_TD = 10
    T_FUTURE = 50
    n_futures = T_FUTURE
    n_steps = 12 if version == "F12" else 24
    LR = 0.001
    BATCH_SIZE = 32
    
    REPRO_MODE = (torch_mode == "repro")
    USE_AUTOCAST = (device.type == "mps") and (not REPRO_MODE)
    USE_AUTOCAST = (device.type == "cuda") and (not REPRO_MODE)
    
    # Seeds
    SEED = 42
    import random
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if device.type == "mps":
        torch.mps.manual_seed(SEED)
        
    if REPRO_MODE:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except Exception:
            pass
        if torch.cuda.is_available():
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        try:
            torch.set_float32_matmul_precision("high")
        except Exception:
            pass
            
    dl_gen = torch.Generator()
    dl_gen.manual_seed(SEED)
    
    raw_file = "/Users/jwlee/models/datasets/^spx_d_1980.csv"
    stock_all = pd.read_csv(raw_file, index_col=0, parse_dates=True)
    
    def init_data(tst_date_str, stock):
        tst_date = datetime.strptime(tst_date_str, "%Y-%m-%d")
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

    def to_float32_array(obj):
        if isinstance(obj, pd.DataFrame):
            tmp = obj.replace('', np.nan).apply(pd.to_numeric, errors='coerce')
            return tmp.to_numpy(dtype=np.float32)
        return np.asarray(obj).astype(np.float32, copy=False)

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
        return split_sequences(sel_dataset, n_steps, n_futures)

    def mk_pred_result(dataset, real_value, pos, duration, n_steps, n_features):
        n_ds = len(dataset)
        n_rv = len(real_value)
        end_ds = min(pos + duration, n_ds)
        end_rv = min(pos + duration + 1, n_rv)
        sel_dataset = dataset[pos:end_ds]
        pred = sel_dataset[-n_steps:, :n_features].reshape(1, n_steps, n_features).astype(np.float32)
        result = real_value[pos:end_rv][-1]
        return pred, result

    class LSTM_model(nn.Module):
        def __init__(self, n_steps, n_features):
            super().__init__()
            self.lstm = nn.LSTM(input_size=n_features, hidden_size=100, num_layers=2, batch_first=True)
            self.fc = nn.Linear(100, n_features)
            for name, param in self.named_parameters():
                if 'weight_ih' in name:
                    nn.init.xavier_uniform_(param.data)
                elif 'weight_hh' in name:
                    nn.init.orthogonal_(param.data)
                elif 'bias' in name:
                    nn.init.zeros_(param.data)
                    n = param.size(0)
                    param.data[n//4:n//2].fill_(0.5)
            nn.init.xavier_uniform_(self.fc.weight)
            nn.init.zeros_(self.fc.bias)

        def forward(self, x):
            out, _ = self.lstm(x)
            return self.fc(out[:, -1, :])

    def train_model(model: nn.Module, X: np.ndarray, y: np.ndarray):
        model.train()
        X_t = torch.from_numpy(X).to(device)
        y_t = torch.from_numpy(y).to(device)
        ds = TensorDataset(X_t, y_t)
        loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False, generator=dl_gen)
        optim = torch.optim.Adam(model.parameters(), lr=LR, eps=1e-07)
        loss_fn = nn.MSELoss()
        for _ in range(EPOCHS):
            for xb, yb in loader:
                optim.zero_grad(set_to_none=True)
                if device.type == "mps" and xb.shape[0] == 1:
                    xb = xb.repeat(2, 1, 1)
                    yb = yb.repeat(2, 1)
                pred = model(xb)
                loss = loss_fn(pred, yb.float())
                loss.backward()
                optim.step()

    def multi_test(pred_np: np.ndarray, result_row, model: nn.Module):
        model.eval()
        with torch.no_grad():
            x = torch.from_numpy(pred_np).to(device)
            if device.type == "mps" and x.shape[0] == 1:
                x = x.repeat(2, 1, 1)
            yhat = model(x)
            if device.type == "mps" and yhat.shape[0] > 1:
                yhat = yhat[:1]
            pred_data = yhat.detach().cpu().numpy()
        tdiff = float(pred_data[0][0])
        return 1 if tdiff > 0 else (-1 if tdiff < 0 else 0)

    def check_result(b_result, s_count, t_result):
        if b_result == 1 and t_result == 1:
            if s_count > 1: s_count -= 1
        elif b_result == 1 and t_result == 0:
            s_count += 1
        elif b_result == 0 and t_result == 0:
            s_count += 1
        else:
            s_count = 1
        return 1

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

    stock, all_data_len = init_data(test_date, stock_all)
    df, df1 = reform_data(stock)
    n_features = np.array(df).shape[1]
    open_price = stock['Open'][test_date]
    close_price = stock['Close'][test_date]
    dataset_all = to_float32_array(df)
    real_value_all = to_float32_array(df1)
    
    a_all = a_60 = a_70 = a_80 = 0
    
    start_time = time.time()
    for x in range(REPEAT):
        pos, duration, TD = _safe_pos_duration(T_POS, T_DURATION, T_TD, all_data_len)
        if pos is None: return
        
        t_rcal = t_rput = t_tcal = t_tput = 0
        t_s = t_f = t_p = 0
        t_v1 = t_v2 = 0
        t_sc = t_sp = t_fc = t_fp = 0
        
        model = LSTM_model(n_steps=n_steps, n_features=n_features).to(device)
        X, y = mk_train_data(dataset_all, pos, duration, n_steps, n_futures)
        train_model(model, X, y)
        
        before_result = 1
        stock_count = 1
        skip_flag = 0
        
        _warmup = all_data_len - pos - duration - TD
        if _warmup > 0: pos += _warmup
        
        for i in range(TD):
            pred, result = mk_pred_result(dataset_all, real_value_all, pos, duration, n_steps, n_features)
            b_rel = float(np.nan_to_num(result[3], nan=0.0))
            t_rel = float(np.nan_to_num(result[4], nan=0.0))
            t_pred = multi_test(pred, result, model)
            
            if t_rel > 0: t_rcal += 1
            elif t_rel < 0: t_rput += 1
            
            if t_pred > 0: t_tcal += 1
            elif t_pred < 0: t_tput += 1
            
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
                    if before_result == 0: skip_flag = 1
                    t_f += 1; t_fp += 1
                    t_v2 -= abs(t_rel) * stock_count
                    stock_count = check_result(before_result, stock_count, 0)
                    before_result = 0
                elif t_pred > 0 and t_rel < 0:
                    if before_result == 0: skip_flag = 1
                    t_f += 1; t_fc += 1
                    t_v2 -= abs(b_rel) * stock_count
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
        
        if x == (REPEAT - 1):
            f_date = datetime.strptime(test_date, "%Y-%m-%d")
            end_date = f_date + timedelta(days=7 * n_futures)
            E_DATE = end_date.strftime("%Y-%m-%d")
            score = (a_all * 100) / (x + 1)
            print(f"Result print: {version}, {x}, {E_DATE}, {test_date}, {open_price:.2f}, {close_price:.2f}, {t_rel:.2f}, {b_rel:.2f}, {a_all}, {a_60}, {a_70}, {a_80}, {score:.2f}%")
            
        del model
        gc.collect()

print("Running M1980_F12 on MPS (TORCH_MODE=repro):")
run_test("F12", "mps", "repro", "2026-02-13")

print("\nRunning M1980_F24 on MPS (TORCH_MODE=repro):")
run_test("F24", "mps", "repro", "2026-02-13")
