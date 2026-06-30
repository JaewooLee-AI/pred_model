import os
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.func import vmap, functional_call
from datetime import datetime, timedelta
import gc
import time

FILENAME = '^spx_d_1980.csv'
START_DATE = '1995-01-01'
END_DATE = '2026-05-22'

REPEAT = 100
EPOCHS = 50
T_DURATION = 450
T_TD = 10
T_FUTURE = 50
LR = 0.001
BATCH_SIZE = 32

def DataReader():
    return pd.read_csv(FILENAME, index_col=0, parse_dates=True)

def reform_data(stock):
    close = stock['Close'].astype(float)
    open_ = stock['Open'].astype(float)
    bgap = close.diff()
    tgap = close - open_
    bgap_r = bgap / close.shift(1)
    tgap_r = tgap / open_

    stock = stock.copy()
    stock['BGAP'] = bgap.fillna(0.0)
    stock['TGAP'] = tgap.fillna(0.0)
    stock['BGAP_R'] = (bgap_r * 100).fillna(0.0)
    stock['TGAP_R'] = (tgap_r * 100).fillna(0.0)
    stock['DDD'] = stock.index.astype(str)

    all_data = stock[['TGAP_R']].round(2).to_numpy(dtype=np.float32)
    all_data1 = stock[['DDD', 'Close', 'Open', 'BGAP', 'TGAP', 'BGAP_R', 'TGAP_R']].round(2).to_numpy(dtype=np.object_)
    return all_data, all_data1

def init_data(test_date, stock):
    dateFormatter = "%Y-%m-%d"
    tst_date = datetime.strptime(test_date, dateFormatter)
    
    # original code extracts data UP TO T_DATE
    end_idx = None
    for i, d in enumerate(stock.index):
        if d >= tst_date:
            end_idx = i
            break
            
    if end_idx is None:
        return stock, len(stock)
    return stock.iloc[:end_idx+1], end_idx+1

from torch.func import stack_module_state

class CustomLSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.W_ih = nn.Linear(input_size, hidden_size * 4)
        self.W_hh = nn.Linear(hidden_size, hidden_size * 4, bias=False)
        
    def forward(self, x, hc):
        h, c = hc
        gates = self.W_ih(x) + self.W_hh(h)
        i, f, o, g = gates.chunk(4, 1)
        i = torch.sigmoid(i)
        f = torch.sigmoid(f)
        o = torch.sigmoid(o)
        g = torch.tanh(g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, c_next

class StatelessLSTM(nn.Module):
    def __init__(self, n_features):
        super().__init__()
        self.cell1 = CustomLSTMCell(n_features, 100)
        self.cell2 = CustomLSTMCell(100, 100)
        self.fc = nn.Linear(100, n_features)

    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        h1 = torch.zeros(batch_size, 100, device=x.device, dtype=x.dtype)
        c1 = torch.zeros(batch_size, 100, device=x.device, dtype=x.dtype)
        h2 = torch.zeros(batch_size, 100, device=x.device, dtype=x.dtype)
        c2 = torch.zeros(batch_size, 100, device=x.device, dtype=x.dtype)
        
        for t in range(seq_len):
            x_t = x[:, t, :]
            h1, c1 = self.cell1(x_t, (h1, c1))
            h2, c2 = self.cell2(h1, (h2, c2))
            
        return self.fc(h2)

import copy
def build_vmap_models(num_models=100, input_size=1, hidden_size=100, device='mps', seed=42):
    torch.manual_seed(seed)
    
    # Create 100 models, initialize weights
    models = []
    for _ in range(num_models):
        m = StatelessLSTM(input_size).to(device)
        # Custom init
        for name, param in m.named_parameters():
            if 'W_ih.weight' in name or 'W_hh.weight' in name:
                nn.init.xavier_uniform_(param.data)
            elif 'bias' in name:
                nn.init.zeros_(param.data)
                # Forget gate bias = 0.5 for cell1 and cell2
                if 'W_ih.bias' in name:
                    n = param.shape[0]
                    param.data[n//4:n//2] = 0.5
        models.append(m)
        
    params, buffers = stack_module_state(models)
    params = {k: nn.Parameter(v.detach().clone()) for k, v in params.items()}
    
    base_model = copy.deepcopy(models[0]).to('meta')
    return base_model, params, buffers

def get_train_test_data(dataset_all, real_value_all, all_data_len, n_steps, n_futures):
    pos = all_data_len - T_DURATION - T_TD
    if pos < 0:
        return None, None, None, None, None
        
    # Train data
    sel_dataset = dataset_all[pos:pos+T_DURATION]
    X_train, y_train = [], []
    for i in range(len(sel_dataset)):
        end_ix = i + n_steps
        if end_ix > len(sel_dataset) - 1 - n_futures:
            break
        X_train.append(sel_dataset[i:end_ix, :])
        y_train.append(sel_dataset[end_ix + n_futures, :])
    X_train = np.array(X_train, dtype=np.float32)
    y_train = np.array(y_train, dtype=np.float32)
    
    # Test data (TD=10)
    X_test = []
    t_rels = []
    
    for i in range(T_TD):
        cur_pos = pos + i
        end_ds = cur_pos + T_DURATION
        
        test_seq = dataset_all[end_ds-n_steps:end_ds, :]
        result_row = real_value_all[end_ds] # end_ds is pos+duration (next step)
        
        X_test.append(test_seq)
        t_rels.append(float(result_row[4])) # TGAP
        
    X_test = np.array(X_test, dtype=np.float32)
    return X_train, y_train, X_test, t_rels, pos

def run_vmap_date(T_DATE, stock_all, n_steps=12, device='mps'):
    stock, all_data_len = init_data(T_DATE, stock_all)
    dataset_all, real_value_all = reform_data(stock)
    
    X_train, y_train, X_test, t_rels, pos = get_train_test_data(dataset_all, real_value_all, all_data_len, n_steps, T_FUTURE)
    if X_train is None:
        return None
        
    base_model, batched_params, buffers = build_vmap_models(num_models=REPEAT, input_size=1, hidden_size=100, device=device)
    optimizer = torch.optim.Adam(batched_params.values(), lr=LR, eps=1e-07)
    
    def forward_single(params, buffers, x):
        return functional_call(base_model, (params, buffers), (x,))
    vmap_forward = vmap(forward_single, in_dims=(0, 0, None))
    
    # Training
    X_train_t = torch.from_numpy(X_train).to(device)
    Y_train_t = torch.from_numpy(y_train).to(device)
    
    for epoch in range(EPOCHS):
        optimizer.zero_grad(set_to_none=True)
        preds = vmap_forward(batched_params, buffers, X_train_t)
        target = Y_train_t.unsqueeze(0).expand(REPEAT, -1, -1)
        loss = torch.nn.functional.mse_loss(preds, target)
        loss.backward()
        optimizer.step()
        
    # Testing
    X_test_t = torch.from_numpy(X_test).to(device)
    with torch.no_grad():
        test_preds = vmap_forward(batched_params, buffers, X_test_t) # Shape (100, 10, 1)
        
    test_preds = test_preds.cpu().numpy()[:, :, 0] # (100, 10)
    
    t_s = np.zeros(REPEAT)
    t_f = np.zeros(REPEAT)
    
    for i in range(T_TD):
        t_rel = t_rels[i]
        pred_i = test_preds[:, i]
        
        t_pred = np.where(pred_i > 0, 1, np.where(pred_i < 0, -1, 0))
        
        if t_rel > 0:
            t_s += (t_pred > 0)
            t_f += (t_pred < 0)
        elif t_rel < 0:
            t_s += (t_pred < 0)
            t_f += (t_pred > 0)
            
    s_rate = np.zeros(REPEAT)
    valid = (t_s + t_f) > 0
    s_rate[valid] = t_s[valid] / (t_s[valid] + t_f[valid])
    
    a_80 = (s_rate >= 0.8).sum()
    a_70 = ((s_rate >= 0.7) & (s_rate < 0.8)).sum()
    a_60 = ((s_rate >= 0.6) & (s_rate < 0.7)).sum()
    a_all = a_80 + a_70 + a_60
    
    f_date = datetime.strptime(T_DATE, "%Y-%m-%d")
    end_date = f_date + timedelta(days=7 * T_FUTURE)
    E_DATE = end_date.strftime("%Y-%m-%d")
    
    score = (a_all * 100) / REPEAT
    
    # Cleanup
    del X_train_t, Y_train_t, X_test_t, test_preds, base_model, batched_params
    gc.collect()
    
    return E_DATE, score

if __name__ == "__main__":
    device = 'mps' if torch.backends.mps.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    stock_all = DataReader()
    test_list = stock_all.loc[START_DATE:END_DATE]
    week_groups = [g for n, g in test_list.groupby(pd.Grouper(freq='W'))]
    pred_date = [d.index.max().strftime("%Y-%m-%d") for d in week_groups if len(d) != 0]
    
    print(f"Total dates to process: {len(pred_date)}")
    
    # Run first 5 dates as a speed test
    start_time = time.time()
    for d in pred_date[-5:]:
        res = run_vmap_date(d, stock_all, n_steps=12, device=device)
        print(f"Date: {d} -> F12: {res}")
        
    print(f"Time for 5 dates: {time.time() - start_time:.2f}s")
