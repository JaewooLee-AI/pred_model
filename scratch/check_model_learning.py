import os
import numpy as np
import pandas as pd
from datetime import datetime
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

raw_file = "data/raw/^spx_d_1980.csv"
stock_all = pd.read_csv(raw_file, index_col=0, parse_dates=True)
test_date = "2026-02-13"

# Replication of data prep
tst_date = datetime.strptime(test_date, "%Y-%m-%d")
week = [g for n, g in stock_all.groupby(pd.Grouper(freq='W'))]
df_date, df_open, df_close = [], [], []
for d in week:
    if d.index.max() <= tst_date:
        if len(d) != 0:
            df_date.append(d.index.max())
            df_open.append(d['Open'][d.index.min()])
            df_close.append(d['Close'][d.index.max()])
stock_week = pd.DataFrame({'Date': df_date, 'Open': df_open, 'Close': df_close}, index=df_date)
stock_week = stock_week.astype({'Open': 'float', 'Close': 'float'})

close = stock_week['Close']
open_ = stock_week['Open']
bgap = close.diff()
tgap = close - open_
bgap_r = bgap / close.shift(1)
tgap_r = tgap / open_
stock_week['BGAP'] = bgap.fillna(0.0)
stock_week['TGAP'] = tgap.fillna(0.0)
stock_week['BGAP_R'] = (bgap_r * 100).fillna(0.0)
stock_week['TGAP_R'] = (tgap_r * 100).fillna(0.0)
stock_week['DDD'] = stock_week.index.astype(str)

dataset_all = stock_week[['TGAP_R']].round(2).to_numpy(dtype=np.float32)
real_value_all = stock_week[['DDD', 'Close', 'Open', 'BGAP', 'TGAP', 'BGAP_R', 'TGAP_R']].round(2).to_numpy()

# Let's train a single model and check outputs
device = torch.device("cpu")
SEED = 42
torch.manual_seed(SEED)
np.random.seed(SEED)

class LSTM_model(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=100, num_layers=2, batch_first=True)
        self.fc = nn.Linear(100, 1)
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

model = LSTM_model()
pos = 1947
duration = 450
n_steps = 24
n_futures = 50

# Train data
sel_dataset = dataset_all[pos:pos + duration]
X, y = [], []
for i in range(len(sel_dataset)):
    end_ix = i + n_steps
    if end_ix > len(sel_dataset) - 1 - n_futures:
        break
    X.append(sel_dataset[i:end_ix, :])
    y.append(sel_dataset[end_ix + n_futures, :])
X = np.array(X)
y = np.array(y)

print("Training data shape X:", X.shape, "y:", y.shape)
print("First 3 train inputs X (last elements):")
for i in range(3):
    print(f"X[{i}]: {X[i, -3:, 0].tolist()} -> y: {y[i, 0]}")

# Train model
X_t = torch.from_numpy(X).to(device)
y_t = torch.from_numpy(y).to(device)
ds = TensorDataset(X_t, y_t)
loader = DataLoader(ds, batch_size=32, shuffle=False)
optim = torch.optim.Adam(model.parameters(), lr=0.001, eps=1e-07)
loss_fn = nn.MSELoss()

model.train()
print("\nEpoch 0 loss:")
for xb, yb in loader:
    optim.zero_grad(set_to_none=True)
    pred = model(xb)
    loss = loss_fn(pred, yb.float())
    loss.backward()
    optim.step()
print(f"Initial epoch loss: {loss.item():.6f}")

for epoch in range(1, 50):
    for xb, yb in loader:
        optim.zero_grad(set_to_none=True)
        pred = model(xb)
        loss = loss_fn(pred, yb.float())
        loss.backward()
        optim.step()
print(f"Final epoch loss: {loss.item():.6f}")

# Test model predictions on the 10 TD steps
model.eval()
print("\n=== Predictions on the 10 Test Steps ===")
with torch.no_grad():
    for i in range(10):
        # get pred at pos + i
        eval_pos = pos + i + (len(stock_week) - pos - duration - 10)
        end_ds = eval_pos + duration
        sel_ds = dataset_all[eval_pos:end_ds]
        pred_x = sel_ds[-n_steps:, :].reshape(1, n_steps, 1).astype(np.float32)
        
        px_t = torch.from_numpy(pred_x).to(device)
        yhat = model(px_t)
        yhat_val = yhat.item()
        
        result = real_value_all[eval_pos:end_ds + 1][-1]
        t_rel = result[4] # TGAP
        
        print(f"Step {i:02d} | Date: {result[0]} | Pred x (last 3): {[round(x, 2) for x in pred_x[0, -3:, 0]]} | yhat: {yhat_val:.6f} | True TGAP: {t_rel:.2f}")
