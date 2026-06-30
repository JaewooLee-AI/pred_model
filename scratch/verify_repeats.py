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

# Config
EPOCHS = 50
T_DURATION = 450
T_POS = 450
T_TD = 10
T_FUTURE = 50
n_steps = 24  # F24 mode
LR = 0.001
BATCH_SIZE = 32

SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.backends.mps.is_available():
    torch.mps.manual_seed(SEED)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def to_float32_array(obj):
    if isinstance(obj, pd.DataFrame):
        tmp = obj.replace('', np.nan)
        tmp = tmp.apply(pd.to_numeric, errors='coerce')
        return tmp.to_numpy(dtype=np.float32)
    arr = np.asarray(obj)
    return arr.astype(np.float32, copy=False)

def init_data(test_date, stock):
    dateFormatter = "%Y-%m-%d"
    tst_date = datetime.strptime(test_date, dateFormatter)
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
    end_ds = min(pos + duration, len(dataset))
    end_rv = min(pos + duration + 1, len(real_value))
    sel_dataset = dataset[pos:end_ds]
    pred = sel_dataset[-n_steps:, :n_features].reshape(1, n_steps, n_features).astype(np.float32)
    result = real_value[pos:end_rv][-1]
    return pred, result

class LSTM_model(nn.Module):
    def __init__(self, n_steps, n_features):
        super(LSTM_model, self).__init__()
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
        out = self.fc(out[:, -1, :])
        return out

def train_model(model, X, y):
    model.train()
    X_t = torch.from_numpy(X).to(DEVICE)
    y_t = torch.from_numpy(y).to(DEVICE)
    ds = TensorDataset(X_t, y_t)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

    optim = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-07)
    loss_fn = nn.MSELoss()

    for _ in range(EPOCHS):
        for xb, yb in loader:
            optim.zero_grad(set_to_none=True)
            if DEVICE.type == "mps" and xb.shape[0] == 1:
                xb = xb.repeat(2, 1, 1)
                yb = yb.repeat(2, 1)
            pred = model(xb)
            loss = loss_fn(pred, yb.float())
            loss.backward()
            optim.step()

def multi_test(pred_np, result_row, model):
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(pred_np).to(DEVICE)
        if DEVICE.type == "mps" and x.shape[0] == 1:
            x = x.repeat(2, 1, 1)
        yhat = model(x)
        if DEVICE.type == "mps" and yhat.shape[0] > 1:
            yhat = yhat[:1]
        pred_data = yhat.cpu().numpy()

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

def run_inference(stock_all, target_date, repeats):
    stock, all_data_len = init_data(target_date, stock_all)
    df, df1 = reform_data(stock)
    n_features = np.array(df).shape[1]
    
    dataset_all = to_float32_array(df)
    real_value_all = to_float32_array(df1)
    
    a_all, a_60, a_70, a_80 = 0, 0, 0, 0
    t_rel_total = 0
    
    # We will use exactly T_POS=450
    duration = T_DURATION
    pos = max(0, all_data_len - duration - T_TD)

    for x in range(repeats):
        t_s = t_f = 0
        t_v1 = t_v2 = 0
        
        model = LSTM_model(n_steps=n_steps, n_features=n_features).to(DEVICE)
        X, y = mk_train_data(dataset_all, pos, duration, n_steps, T_FUTURE)
        if X.shape[0] == 0:
            return 0.0 # Error fallback
            
        train_model(model, X, y)
        
        before_result = 1
        stock_count = 1
        skip_flag = 0
        
        sim_pos = pos
        for i in range(T_TD):
            pred, result = mk_pred_result(dataset_all, real_value_all, sim_pos, duration, n_steps, n_features)
            if pred is None or result is None: break
                
            b_rel = float(np.nan_to_num(result[3], nan=0.0))
            t_rel = float(np.nan_to_num(result[4], nan=0.0))
            t_pred = multi_test(pred, result, model)
            
            if skip_flag == 0:
                if t_pred > 0 and t_rel > 0:
                    t_s += 1; t_v1 += abs(t_rel) * stock_count; stock_count = check_result(before_result, stock_count, 1); before_result = 1
                elif t_pred < 0 and t_rel < 0:
                    t_s += 1; t_v1 += abs(t_rel) * stock_count; stock_count = check_result(before_result, stock_count, 1); before_result = 1
                elif t_pred < 0 and t_rel > 0:
                    if before_result == 0: skip_flag = 1
                    t_f += 1; t_v2 -= abs(t_rel) * stock_count; stock_count = check_result(before_result, stock_count, 0); before_result = 0
                elif t_pred > 0 and t_rel < 0:
                    if before_result == 0: skip_flag = 1
                    t_f += 1; t_v2 -= abs(b_rel) * stock_count; stock_count = check_result(before_result, stock_count, 0); before_result = 0
            else:
                if (t_pred > 0 and t_rel > 0) or (t_pred < 0 and t_rel < 0): skip_flag = 0
            sim_pos += 1
            
        s_rate = t_s / (t_s + t_f) if (t_s + t_f) > 0 else 0.0
        if s_rate >= 0.8: a_80 += 1
        elif 0.7 <= s_rate < 0.8: a_70 += 1
        elif 0.6 <= s_rate < 0.7: a_60 += 1
        a_all = a_80 + a_70 + a_60
        
        del model, X, y
        if DEVICE.type == "mps": torch.mps.empty_cache()
        gc.collect()

    final_prob = (a_all * 100) / repeats
    return final_prob

def run_all_assets():
    ASSETS = [
        ('SP500', '^spx_d_1980.csv'), ('NASDAQ', '^ndq_d_1980.csv'), ('KOSPI', '^kospi_d_1980.csv'),
        ('GOLD', 'xauusd_d_1980.csv'), ('10YUSB', '10yusy_b_d_1980.csv'), ('DX', 'dx_d_1980.csv'),
        ('USDKRW', 'usdkrw_d_1980.csv'), ('USDJPY', 'usdjpy_d_1980.csv'), ('USDEUR', 'usdeur_d_2000.csv'), ('WTI', 'wti_d_2000.csv')
    ]
    
    BASE_DIR = '/Users/jwlee/project/pred_model/V3/datasets'
    TARGET_DATE = '2024-03-01' # Choose a recent past date to test on
    
    results = []
    print(f"Starting Verification Script for all 10 assets on Target Date: {TARGET_DATE}")
    print("-" * 50)
    
    for asset, filename in ASSETS:
        file_path = os.path.join(BASE_DIR, filename)
        if not os.path.exists(file_path):
            print(f"[SKIP] {asset}: Data file {filename} not found.")
            continue
            
        stock_all = pd.read_csv(file_path, index_col=0, parse_dates=True)
        
        print(f"[{asset}] Running REPEAT=50...")
        start_time = time.time()
        prob_50 = run_inference(stock_all, TARGET_DATE, 50)
        t50 = time.time() - start_time
        
        print(f"[{asset}] Running REPEAT=100...")
        start_time = time.time()
        prob_100 = run_inference(stock_all, TARGET_DATE, 100)
        t100 = time.time() - start_time
        
        diff = prob_100 - prob_50
        print(f"[{asset}] Done! 50_Prob: {prob_50:.2f}%, 100_Prob: {prob_100:.2f}%, Diff: {diff:+.2f}p (Time: {t50+t100:.1f}s)")
        
        results.append({
            'Asset': asset,
            'Prob_50': prob_50,
            'Prob_100': prob_100,
            'Diff_Point': diff
        })
        
    df = pd.DataFrame(results)
    out_path = '/Users/jwlee/project/pred_model/scratch/repeat_verification_results.csv'
    df.to_csv(out_path, index=False)
    print("\n=== FINAL RESULTS ===")
    print(df.to_string())
    print(f"Saved to {out_path}")

if __name__ == "__main__":
    run_all_assets()
