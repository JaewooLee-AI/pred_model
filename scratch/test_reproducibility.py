import os
import random
import numpy as np
import pandas as pd
from datetime import datetime
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

def run_run(device_name, raw_file, test_date):
    device = torch.device(device_name)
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

    stock, all_data_len = init_data(test_date, stock_all)
    df, df1 = reform_data(stock)
    n_features = np.array(df).shape[1]
    dataset_all = to_float32_array(df)
    real_value_all = to_float32_array(df1)
    
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if device.type == "mps":
        torch.mps.manual_seed(SEED)
        
    dl_gen = torch.Generator()
    dl_gen.manual_seed(SEED)

    # Let's run twice to verify run-to-run consistency on the same device
    outputs = []
    for run_idx in range(2):
        random.seed(SEED)
        np.random.seed(SEED)
        torch.manual_seed(SEED)
        if device.type == "mps":
            torch.mps.manual_seed(SEED)
            
        pos = all_data_len - 450 - 10
        model = LSTM_model(n_steps=12, n_features=n_features)
        init_w = model.lstm.weight_ih_l0.mean().item()
        
        model = model.to(device)
        
        X, y = mk_train_data(dataset_all, pos, 450, 12, 50)
        X_t = torch.from_numpy(X).to(device)
        y_t = torch.from_numpy(y).to(device)
        
        ds = TensorDataset(X_t, y_t)
        loader = DataLoader(ds, batch_size=32, shuffle=False, generator=dl_gen)
        
        optim = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-07)
        loss_fn = nn.MSELoss()
        
        model.train()
        for epoch in range(50):
            for xb, yb in loader:
                optim.zero_grad(set_to_none=True)
                if device.type == "mps" and xb.shape[0] == 1:
                    xb = xb.repeat(2, 1, 1)
                    yb = yb.repeat(2, 1)
                pred = model(xb)
                loss = loss_fn(pred, yb.float())
                loss.backward()
                optim.step()
                
        model.eval()
        with torch.no_grad():
            eval_pos = pos + (all_data_len - pos - 450 - 10)
            pred, result = mk_pred_result(dataset_all, real_value_all, eval_pos, 450, 12, n_features)
            px = torch.from_numpy(pred).to(device)
            if device.type == "mps" and px.shape[0] == 1:
                px = px.repeat(2, 1, 1)
            yhat = model(px)
            if device.type == "mps" and yhat.shape[0] > 1:
                yhat = yhat[:1]
            tdiff = float(yhat.cpu().numpy()[0][0])
            outputs.append(tdiff)
            
    print(f"[{device_name}] Run 1: {outputs[0]:.8f} | Run 2: {outputs[1]:.8f} | Matches? {abs(outputs[0] - outputs[1]) < 1e-12}")

print("Checking CPU reproducibility:")
run_run("cpu", "data/raw/^spx_d_2000.csv", "2026-02-13")

if torch.backends.mps.is_available():
    print("\nChecking MPS reproducibility:")
    run_run("mps", "data/raw/^spx_d_2000.csv", "2026-02-13")
