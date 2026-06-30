import os
import random
import gc
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Force CPU/MPS devices
def run_comparison(device_name, raw_file, test_date, num_repeats=5):
    print(f"\n--- Running on DEVICE: {device_name} ---")
    device = torch.device(device_name)
    
    # Read raw data
    stock_all = pd.read_csv(raw_file, index_col=0, parse_dates=True)
    
    # helper functions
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

    # Run data prep
    stock, all_data_len = init_data(test_date, stock_all)
    df, df1 = reform_data(stock)
    n_features = np.array(df).shape[1]
    dataset_all = to_float32_array(df)
    real_value_all = to_float32_array(df1)
    
    # Train configurations
    SEED = 42
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if device.type == "mps":
        torch.mps.manual_seed(SEED)
        
    dl_gen = torch.Generator()
    dl_gen.manual_seed(SEED)

    # Perform repeats
    for x in range(num_repeats):
        # We reseed at the beginning of each repeat for reproducibility
        rep_seed = SEED + x
        random.seed(rep_seed)
        np.random.seed(rep_seed)
        torch.manual_seed(rep_seed)
        if device.type == "mps":
            torch.mps.manual_seed(rep_seed)
            
        pos, duration, TD = _safe_pos_duration(450, 450, 10, all_data_len)
        
        # Initialize model (always initialized on CPU to ensure same initial weights!)
        torch.manual_seed(rep_seed)
        model = LSTM_model(n_steps=12, n_features=n_features)
        
        # Print first weight mean to verify identical init
        init_weight_mean = model.lstm.weight_ih_l0.mean().item()
        
        # Move model to device
        model = model.to(device)
        
        X, y = mk_train_data(dataset_all, pos, duration, 12, 50)
        X_t = torch.from_numpy(X).to(device)
        y_t = torch.from_numpy(y).to(device)
        
        # DataLoader
        ds = TensorDataset(X_t, y_t)
        loader = DataLoader(ds, batch_size=32, shuffle=False, generator=dl_gen)
        
        optim = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-07)
        loss_fn = nn.MSELoss()
        
        # Training
        model.train()
        for epoch in range(50):
            epoch_loss = 0.0
            for xb, yb in loader:
                optim.zero_grad(set_to_none=True)
                if device.type == "mps" and xb.shape[0] == 1:
                    xb = xb.repeat(2, 1, 1)
                    yb = yb.repeat(2, 1)
                
                pred = model(xb)
                loss = loss_fn(pred, yb.float())
                loss.backward()
                optim.step()
                epoch_loss += loss.item()
        
        # Eval
        model.eval()
        with torch.no_grad():
            # Get pred on last day of warmup
            _warmup = all_data_len - pos - duration - TD
            eval_pos = pos + _warmup
            
            # Predict TD times
            votes = []
            predictions = []
            for i in range(TD):
                pred, result = mk_pred_result(dataset_all, real_value_all, eval_pos + i, duration, 12, n_features)
                px = torch.from_numpy(pred).to(device)
                if device.type == "mps" and px.shape[0] == 1:
                    px = px.repeat(2, 1, 1)
                yhat = model(px)
                if device.type == "mps" and yhat.shape[0] > 1:
                    yhat = yhat[:1]
                tdiff = float(yhat.cpu().numpy()[0][0])
                predictions.append(tdiff)
                vote = 1 if tdiff > 0 else (-1 if tdiff < 0 else 0)
                votes.append(vote)
                
            print(f"  Rep {x:02d} | Init W Mean: {init_weight_mean:.8f} | Last Epoch Loss Sum: {epoch_loss:.8f}")
            print(f"          | First Pred: {predictions[0]:.8f} | Preds: {[round(p,4) for p in predictions[:3]]}...")
            print(f"          | Votes: {votes}")

# Run comparison on CPU and MPS
print("Comparing M2000 F12 on SP500 for test_date 2026-02-13")
run_comparison("cpu", "data/raw/^spx_d_2000.csv", "2026-02-13", num_repeats=3)
if torch.backends.mps.is_available():
    run_comparison("mps", "data/raw/^spx_d_2000.csv", "2026-02-13", num_repeats=3)
else:
    print("MPS not available!")
