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
T_FUTURE = 24
n_steps = 24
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

def init_data_return_expected(test_date, stock):
    dateFormatter = "%Y-%m-%d"
    tst_date = datetime.strptime(test_date, dateFormatter)
    week = [g for n, g in stock.groupby(pd.Grouper(freq='W'))]
    df_date, df_open, df_close = [], [], []
    for d in week:
        if d.index.max() <= tst_date:
            if len(d) != 0:
                s_date, e_date = d.index.min(), d.index.max()
                df_date.append(e_date)
                df_open.append(d['Open'][s_date])
                df_close.append(d['Close'][e_date])
    stock_week = pd.DataFrame({'Date': df_date, 'Open': df_open, 'Close': df_close}, index=df_date)
    stock_week = stock_week.astype({'Open': 'float', 'Close': 'float'})
    
    # Calculate expected target date (50 weeks ahead of the last date)
    if len(df_date) > 0:
        expected_date = (df_date[-1] + timedelta(weeks=50)).strftime('%Y-%m-%d')
    else:
        expected_date = None
        
    return stock_week, len(stock_week), expected_date

def reform_data(stock):
    close, open_ = stock['Close'].astype(float), stock['Open'].astype(float)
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

def run_inference(stock_all, execution_date, repeats):
    stock, all_data_len, expected_date = init_data_return_expected(execution_date, stock_all)
    df, df1 = reform_data(stock)
    n_features = np.array(df).shape[1]
    dataset_all, real_value_all = to_float32_array(df), to_float32_array(df1)
    a_all = 0
    duration, pos = T_DURATION, max(0, all_data_len - T_DURATION - T_TD)

    for x in range(repeats):
        t_s = t_f = t_v1 = t_v2 = 0
        model = LSTM_model(n_steps=n_steps, n_features=n_features).to(DEVICE)
        X, y = mk_train_data(dataset_all, pos, duration, n_steps, T_FUTURE)
        if X.shape[0] == 0: return 0.0, expected_date
        train_model(model, X, y)
        
        before_result, stock_count, skip_flag, sim_pos = 1, 1, 0, pos
        for i in range(T_TD):
            pred, result = mk_pred_result(dataset_all, real_value_all, sim_pos, duration, n_steps, n_features)
            if pred is None or result is None: break
            b_rel, t_rel = float(np.nan_to_num(result[3], nan=0.0)), float(np.nan_to_num(result[4], nan=0.0))
            t_pred = multi_test(pred, result, model)
            
            if skip_flag == 0:
                if (t_pred > 0 and t_rel > 0) or (t_pred < 0 and t_rel < 0):
                    t_s += 1; t_v1 += abs(t_rel) * stock_count; stock_count = check_result(before_result, stock_count, 1); before_result = 1
                else:
                    if before_result == 0: skip_flag = 1
                    t_f += 1; t_v2 -= abs(t_rel if t_pred < 0 else b_rel) * stock_count; stock_count = check_result(before_result, stock_count, 0); before_result = 0
            else:
                if (t_pred > 0 and t_rel > 0) or (t_pred < 0 and t_rel < 0): skip_flag = 0
            sim_pos += 1
            
        s_rate = t_s / (t_s + t_f) if (t_s + t_f) > 0 else 0.0
        if s_rate >= 0.6: a_all += 1
        
        del model, X, y
        if DEVICE.type == "mps": torch.mps.empty_cache()
        gc.collect()

    return (a_all * 100) / repeats, expected_date

def main():
    # To get Target Date = 2024-03-01, Execution Date must be exactly 50 weeks prior -> 2023-03-17
    EXECUTION_DATE = '2023-03-17'
    ASSETS = [
        ('SP500', '^spx_d_1980.csv', 'SP500_M1980_F24'),
        ('DX', 'dx_d_1980.csv', 'DX_M1980_F24'),
        ('KOSPI', '^kospi_d_1980.csv', 'KOSPI_M1980_F24')
    ]
    
    results = []
    
    for asset, fname, col in ASSETS:
        print(f"[{asset}] Testing Execution Date: {EXECUTION_DATE}...")
        stock_all = pd.read_csv(f'/Users/jwlee/project/pred_model/V3/datasets/{fname}', index_col=0, parse_dates=True)
        fresh_100_val, exp_date = run_inference(stock_all, EXECUTION_DATE, 100)
        
        df_real = pd.read_csv(f'/Users/jwlee/project/pred_model/V3/models/{asset}.csv')
        row = df_real[df_real['Date'] == exp_date]
        if row.empty:
            print(f"[{asset}] CSV missing expected date {exp_date}!")
            real_val = np.nan
        else:
            real_val = float(row[col].values[0])
            
        diff = fresh_100_val - real_val
        print(f"[{asset}] Target CSV Date: {exp_date} | Actual CSV: {real_val} | Fresh 100: {fresh_100_val} | Diff: {diff}")
        
        results.append({
            'Asset': asset,
            'Execution_Date': EXECUTION_DATE,
            'Target_Date': exp_date,
            'Actual_CSV': real_val,
            'Fresh_100': fresh_100_val,
            'Diff': diff
        })
        
    df_res = pd.DataFrame(results)
    print("\n=== CORRECTED COMPARISON RESULTS ===")
    print(df_res.to_string())

if __name__ == '__main__':
    main()
