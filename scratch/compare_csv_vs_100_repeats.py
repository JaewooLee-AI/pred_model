import os
import time
import numpy as np
import pandas as pd
import gc
import warnings
from datetime import datetime
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings('ignore')

# Config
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
    duration = T_DURATION
    pos = max(0, all_data_len - duration - T_TD)

    for x in range(repeats):
        t_s = t_f = 0
        t_v1 = t_v2 = 0
        model = LSTM_model(n_steps=n_steps, n_features=n_features).to(DEVICE)
        X, y = mk_train_data(dataset_all, pos, duration, n_steps, T_FUTURE)
        if X.shape[0] == 0: return 0.0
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

    return (a_all * 100) / repeats

def main():
    TARGET_DATE = '2024-03-01'
    COL_MAP = {
        'GOLD': 'GOLD_M1980_F24',
        'WTI': 'WTI_M2000_F24',
        'USDKRW': 'USDKRW_M1980_F24',
        'NASDAQ': 'NASDAQ_M1980_F24',
        'USDJPY': 'USDJPY_M1980_F24',
        'USDEUR': 'USDEUR_M2000_F24',
        'DX': 'DX_M1980_F24',
        '10YUSB': '10YUSB_M1980_F24',
        'KOSPI': 'KOSPI_M1980_F24',
        'SP500': 'SP500_M1980_F24'
    }
    
    # Load previously verified results (contains the 100-repeat calculations)
    prev_results_path = '/Users/jwlee/project/pred_model/scratch/repeat_verification_results.csv'
    df_prev = pd.read_csv(prev_results_path)
    prob_100_map = dict(zip(df_prev['Asset'], df_prev['Prob_100']))
    
    # We still need to compute WTI 100 repeats since it failed last time
    print("[WTI] Running REPEAT=100 for WTI (since it was skipped earlier)...")
    wti_path = '/Users/jwlee/project/pred_model/V3/datasets/wti_d.csv'
    wti_data = pd.read_csv(wti_path, index_col=0, parse_dates=True)
    wti_100 = run_inference(wti_data, TARGET_DATE, 100)
    prob_100_map['WTI'] = wti_100
    print(f"[WTI] Generated Fresh 100_Prob: {wti_100}%")
    
    results = []
    
    for asset, col in COL_MAP.items():
        csv_path = f"/Users/jwlee/project/pred_model/V3/models/{asset}.csv"
        df_real = pd.read_csv(csv_path)
        
        # Get the row corresponding to TARGET_DATE
        row = df_real[df_real['Date'].str.startswith('2024-03-01')]
        if row.empty:
            # Fallback to closest before
            df_real['DateObj'] = pd.to_datetime(df_real['Date'])
            df_real = df_real[df_real['DateObj'] <= '2024-03-01'].sort_values('DateObj', ascending=False)
            row = df_real.head(1)
            
        real_csv_val = float(row[col].values[0])
        fresh_100_val = prob_100_map[asset]
        diff = fresh_100_val - real_csv_val
        
        results.append({
            'Asset': asset,
            'Actual_CSV_Value': real_csv_val,
            'Fresh_100_Prob': fresh_100_val,
            'Diff_Point': diff
        })
        
    df_final = pd.DataFrame(results)
    out_path = '/Users/jwlee/project/pred_model/scratch/csv_vs_fresh100_comparison.csv'
    df_final.to_csv(out_path, index=False)
    print("\n=== CSV vs 100-REPEAT FRESH COMPARISON (Date: 2024-03-01) ===")
    print(df_final.to_string())

if __name__ == '__main__':
    main()
