import os
import time
import numpy as np
import pandas as pd
import gc
import warnings
from datetime import datetime, timedelta
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore')

EPOCHS = 50
T_DURATION = 450
T_POS = 450
T_TD = 10
LR = 0.001
BATCH_SIZE = 32

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.backends.mps.is_available(): torch.mps.manual_seed(SEED)
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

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

def train_model(model, X, y):
    model.train()
    X_t, y_t = torch.from_numpy(X).to(DEVICE), torch.from_numpy(y).to(DEVICE)
    loader = DataLoader(TensorDataset(X_t, y_t), batch_size=BATCH_SIZE, shuffle=False)
    optim = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-07)
    loss_fn = nn.MSELoss()
    for _ in range(EPOCHS):
        for xb, yb in loader:
            optim.zero_grad(set_to_none=True)
            if DEVICE.type == "mps" and xb.shape[0] == 1:
                xb, yb = xb.repeat(2, 1, 1), yb.repeat(2, 1)
            loss = loss_fn(model(xb), yb.float())
            loss.backward()
            optim.step()

def multi_test(pred_np, result_row, model):
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(pred_np).to(DEVICE)
        if DEVICE.type == "mps" and x.shape[0] == 1: x = x.repeat(2, 1, 1)
        yhat = model(x)
        if DEVICE.type == "mps" and yhat.shape[0] > 1: yhat = yhat[:1]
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

def run_inference(stock_all, execution_date, repeats, n_steps, t_future, is_vol4=False):
    stock, all_data_len = init_data(execution_date, stock_all)
    df, df1 = reform_data(stock, is_vol4=is_vol4)
    n_features = np.array(df).shape[1]
    dataset_all, real_value_all = to_float32_array(df), to_float32_array(df1)
    
    a_80, a_70, a_60 = 0, 0, 0
    a_all = 0

    for x in range(repeats):
        pos, duration, TD = _safe_pos_duration(T_POS, T_DURATION, T_TD, all_data_len)
        if pos is None: return 0.0

        t_s = t_f = t_v1 = t_v2 = 0
        model = LSTM_model(n_steps=n_steps, n_features=n_features).to(DEVICE)
        
        X, y = mk_train_data(dataset_all, pos, duration, n_steps, t_future)
        if X.shape[0] > 0:
            train_model(model, X, y)
        
        before_result, stock_count, skip_flag = 1, 1, 0
        _warmup = all_data_len - pos - duration - TD
        if _warmup > 0:
            pos += _warmup
            
        for i in range(TD):
            pred, result = mk_pred_result(dataset_all, real_value_all, pos, duration, n_steps, n_features)
            if pred is None or result is None: break
            b_rel, t_rel = float(np.nan_to_num(result[3], nan=0.0)), float(np.nan_to_num(result[4], nan=0.0))
            t_pred = multi_test(pred, result, model)
            
            if skip_flag == 0:
                if (t_pred > 0 and t_rel > 0) or (t_pred < 0 and t_rel < 0):
                    t_s += 1; t_v1 += abs(t_rel) * stock_count; stock_count = check_result(before_result, stock_count, 1); before_result = 1
                elif (t_pred < 0 and t_rel > 0) or (t_pred > 0 and t_rel < 0):
                    if before_result == 0: skip_flag = 1
                    t_f += 1; t_v2 -= abs(t_rel if t_pred < 0 else b_rel) * stock_count; stock_count = check_result(before_result, stock_count, 0); before_result = 0
            else:
                if (t_pred > 0 and t_rel > 0) or (t_pred < 0 and t_rel < 0): skip_flag = 0
            pos += 1
            
        s_rate = t_s / (t_s + t_f) if (t_s + t_f) > 0 else 0.0
        
        if s_rate >= 0.8: a_80 += 1
        elif 0.7 <= s_rate < 0.8: a_70 += 1
        elif 0.6 <= s_rate < 0.7: a_60 += 1
        
        a_all = a_80 + a_70 + a_60
        
        del model, X, y
        if DEVICE.type == "mps": torch.mps.empty_cache()
        gc.collect()

    return (a_all * 100) / repeats

def main():
    EXEC_DATE = '2024-03-01'
    REPEATS = 300
    print(f"=== Starting SP500 F6/VOL4_F6 Reconstruction Test ===")
    
    # Load actual CSV values to compare
    csv_path = '/Users/jwlee/project/pred_model/V3/models/SP500.csv'
    sp500_csv = pd.read_csv(csv_path)
    csv_row = sp500_csv[sp500_csv['Date'].str.startswith(EXEC_DATE)]
    
    actual_1980_f6 = float(csv_row['SP500_M1980_F6'].iloc[0]) if not csv_row.empty else None
    actual_2000_f6 = float(csv_row['SP500_M2000_F6'].iloc[0]) if not csv_row.empty else None
    actual_1980_vol4 = float(csv_row['SP500_M1980_VOL4_F6'].iloc[0]) if not csv_row.empty else None
    
    # Load raw data
    stock_1980 = pd.read_csv('/Users/jwlee/project/pred_model/V3/datasets/^spx_d_1980.csv', index_col=0, parse_dates=True)
    stock_2000 = pd.read_csv('/Users/jwlee/project/pred_model/V3/datasets/^spx_d_2000.csv', index_col=0, parse_dates=True)
    
    results = []
    
    print("\n[1] M1980_F6 (T_POS=450, n_steps=6, T_FUTURE=6)")
    start = time.time()
    val_1980_f6 = run_inference(stock_1980, EXEC_DATE, REPEATS, n_steps=6, t_future=6, is_vol4=False)
    diff = abs(val_1980_f6 - actual_1980_f6) if actual_1980_f6 is not None else 0
    results.append(('M1980_F6', actual_1980_f6, val_1980_f6, diff))
    print(f"-> Done in {time.time()-start:.2f}s | Fresh: {val_1980_f6} | Old CSV: {actual_1980_f6} | Diff: {diff}")
    
    print("\n[2] M2000_F6 (T_POS=450, n_steps=6, T_FUTURE=6)")
    start = time.time()
    val_2000_f6 = run_inference(stock_2000, EXEC_DATE, REPEATS, n_steps=6, t_future=6, is_vol4=False)
    diff = abs(val_2000_f6 - actual_2000_f6) if actual_2000_f6 is not None else 0
    results.append(('M2000_F6', actual_2000_f6, val_2000_f6, diff))
    print(f"-> Done in {time.time()-start:.2f}s | Fresh: {val_2000_f6} | Old CSV: {actual_2000_f6} | Diff: {diff}")
    
    print("\n[3] M1980_VOL4_F6 (T_POS=450, n_steps=6, T_FUTURE=6, Target=VOL_4_Close)")
    start = time.time()
    val_1980_vol4 = run_inference(stock_1980, EXEC_DATE, REPEATS, n_steps=6, t_future=6, is_vol4=True)
    diff = abs(val_1980_vol4 - actual_1980_vol4) if actual_1980_vol4 is not None else 0
    results.append(('M1980_VOL4_F6', actual_1980_vol4, val_1980_vol4, diff))
    print(f"-> Done in {time.time()-start:.2f}s | Fresh: {val_1980_vol4} | Old CSV: {actual_1980_vol4} | Diff: {diff}")
    
    print("\n=== RECONSTRUCTION VERIFICATION RESULTS ===")
    print(f"{'Model':<15} {'Old_CSV':<10} {'Fresh_50':<10} {'Diff':<10}")
    for m, o, f, d in results:
        print(f"{m:<15} {str(o):<10} {str(f):<10} {str(d):<10}")
        
if __name__ == '__main__':
    main()
