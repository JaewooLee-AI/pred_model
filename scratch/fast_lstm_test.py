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
# Configuration for LOW POWER 
# -----------------------------
FILENAME = 'datasets/^spx_d_1980.csv'
TARGET_DATES = [
    '2025-01-03', '2025-01-10', '2025-01-17', '2025-01-24', '2025-01-31',
    '2025-02-07', '2025-02-14', '2025-02-21', '2025-02-28', '2025-03-07'
]

# LIGHTWEIGHT SETTINGS to prevent fan noise
REPEAT = 15     # Reduced from 100
EPOCHS = 50     # Max epochs, but early stopping will kill it sooner
BATCH_SIZE = 32
LR = 0.001

DEVICE = torch.device("cpu")
torch.set_num_threads(1) 

# -----------------------------
# Helpers (from fast_M1980_F6.py)
# -----------------------------
def DataReader(): return pd.read_csv(FILENAME, index_col=0, parse_dates=True)

def to_float32_array(obj):
    tmp = obj.replace('', np.nan)
    tmp = tmp.apply(pd.to_numeric, errors='coerce')
    return tmp.to_numpy(dtype=np.float32)

def init_data(test_date, stock):
    dateFormatter = "%Y-%m-%d"
    tst_date = datetime.strptime(test_date, dateFormatter)
    week = [g for n, g in stock.groupby(pd.Grouper(freq='W'))]
    df_date, df_open, df_close = [], [], []
    for d in week:
        if d.index.max() <= tst_date:
            if len(d) != 0:
                df_date.append(d.index.max())
                df_open.append(d['Open'][d.index.min()])
                df_close.append(d['Close'][d.index.max()])
    stock_week = pd.DataFrame({'Date': df_date, 'Open': df_open, 'Close': df_close}, index=df_date)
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
        if end_ix > len(sequences) - 1 - n_future: break
        X.append(sequences[i:end_ix, :])
        y.append(sequences[end_ix + n_future, :])
    return np.array(X), np.array(y)

# ---------------------------------------------------------
# F6 Model Architecture & Early Stopping
# ---------------------------------------------------------
class LSTM_model(nn.Module):
    def __init__(self, n_steps, n_features):
        super(LSTM_model, self).__init__()
        self.lstm = nn.LSTM(n_features, 100, num_layers=2, batch_first=True)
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

def train_model_fast(model: nn.Module, X: np.ndarray, y: np.ndarray):
    model.train()
    X_t = torch.from_numpy(X).to(DEVICE)
    y_t = torch.from_numpy(y).to(DEVICE)
    ds = TensorDataset(X_t, y_t)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)

    optim = torch.optim.Adam(model.parameters(), lr=LR)
    loss_fn = nn.MSELoss()
    
    prev_loss = float('inf')
    # EARLY STOPPING LOGIC: If loss improves less than 1e-4, stop early.
    for epoch in range(EPOCHS):
        epoch_loss = 0
        for xb, yb in loader:
            optim.zero_grad(set_to_none=True)
            pred = model(xb)
            loss = loss_fn(pred, yb.float())
            loss.backward()
            optim.step()
            epoch_loss += loss.item()
            
        # Early Stopping trigger
        if abs(prev_loss - epoch_loss) < 1e-4:
            break
        prev_loss = epoch_loss

# -----------------------------
# Run logic
# -----------------------------
def multi_test(pred_np, result_row, model):
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(pred_np).to(DEVICE)
        yhat = model(x)
        pred_data = yhat.detach().cpu().numpy()
    tdiff = float(pred_data[0][0])
    return 1 if tdiff > 0 else -1 if tdiff < 0 else 0

def run_fast_date(T_DATE):
    # Set seed for repeatability
    SEED = 42
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    import random
    random.seed(SEED)
    
    stock_all_local = DataReader()
    stock, all_data_len = init_data(T_DATE, stock_all_local)
    df, df1 = reform_data(stock)
    n_features = np.array(df).shape[1]
    
    dataset_all = to_float32_array(df)
    real_value_all = to_float32_array(df1)
    
    a_all = 0
    # Simulate single process execution smoothly
    for x in range(REPEAT):
        pos, duration, TD = all_data_len - 450 - 10, 450, 10
        if pos < 0: return None
        
        model = LSTM_model(n_steps=6, n_features=n_features).to(DEVICE)
        X, y = split_sequences(dataset_all[pos:pos+duration], 6, 50)
        
        train_model_fast(model, X, y) # Fast training
        
        # Testing loop
        t_s = t_f = 0
        before_result = 1
        stock_count = 1
        pos += (all_data_len - pos - duration - TD)
        
        for i in range(TD):
            end_ds = pos + duration
            end_rv = pos + duration + 1
            if end_ds >= len(dataset_all) or end_rv >= len(real_value_all): break
            
            sel_dataset = dataset_all[pos:end_ds]
            pred = sel_dataset[-6:, :n_features].reshape(1, 6, n_features).astype(np.float32)
            result = real_value_all[pos:end_rv][-1]
            
            t_rel = float(np.nan_to_num(result[4], nan=0.0))
            t_pred = multi_test(pred, result, model)
            
            if (t_pred > 0 and t_rel > 0) or (t_pred < 0 and t_rel < 0):
                t_s += 1
            elif (t_pred < 0 and t_rel > 0) or (t_pred > 0 and t_rel < 0):
                t_f += 1
                
            pos += 1
            
        s_rate = t_s / (t_s + t_f) if (t_s + t_f) > 0 else 0.0
        if s_rate >= 0.6: a_all += 1
        
        del model
        gc.collect()

    # Calculate final score out of 100 (scaled up from REPEAT)
    score = (a_all * 100) / REPEAT
    return score

if __name__ == "__main__":
    print("Initializing LOW-POWER Fast LSTM Test...")
    
    # 1. Load Legacy 100-Repeat Scores
    master_df = pd.read_csv('output/SP500.csv', index_col=0, parse_dates=True)
    
    results = []
    print("-" * 50)
    print(f"{'Date':<15} | {'Legacy(100x)':<15} | {'Fast(15x)':<15} | {'Diff'}")
    print("-" * 50)
    
    total_diff = 0
    valid_count = 0
    
    for t_date in TARGET_DATES:
        try:
            legacy_score = master_df.loc[pd.to_datetime(t_date) + timedelta(days=7*50), 'SP500_M1980_F6']
        except KeyError:
            continue
            
        start_t = time.time()
        fast_score = run_fast_date(t_date)
        elapsed = time.time() - start_t
        
        diff = abs(legacy_score - fast_score)
        total_diff += diff
        valid_count += 1
        
        print(f"{t_date:<15} | {legacy_score:<15.1f} | {fast_score:<15.1f} | {diff:.1f} (took {elapsed:.1f}s)")
        
    print("-" * 50)
    if valid_count > 0:
        print(f"Average Error (MAE): {total_diff / valid_count:.2f} points")
    print("Test Complete.")
