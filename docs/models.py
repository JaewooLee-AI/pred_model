import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
import torch
import torch.nn as nn
from torch.func import stack_module_state, functional_call
import copy
import numpy as np
import xgboost as xgb

class CustomLSTMCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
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
    def __init__(self, n_steps, n_features):
        super().__init__()
        self.cell1 = CustomLSTMCell(n_features, 100)
        self.cell2 = CustomLSTMCell(100, 100)
        self.fc = nn.Linear(100, n_features)

        # Initialize Forget gate bias to 0.5 for both cells
        for cell in [self.cell1, self.cell2]:
            nn.init.xavier_uniform_(cell.W_ih.weight)
            nn.init.orthogonal_(cell.W_hh.weight)
            nn.init.zeros_(cell.W_ih.bias)
            # forget gate is the second chunk (index 1) of the 4 chunks
            cell.W_ih.bias.data[100:200].fill_(0.5)

        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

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


class HybridEnsemble:
    def __init__(self, n_models, n_steps, n_features, device='cpu'):
        self.n_models = n_models
        self.device = device
        self.n_steps = n_steps
        self.n_features = n_features
        
        # Initialize LSTMs
        models = [StatelessLSTM(n_steps, n_features).to(device) for _ in range(n_models)]
        params, buffers = stack_module_state(models)
        
        # Ensure parameters require grad for training
        self.params = {k: v.detach().clone().requires_grad_() for k, v in params.items()}
        self.buffers = {k: v.clone() for k, v in buffers.items()}
        
        self.base_model = copy.deepcopy(models[0]).to('meta')
        
        from sklearn.ensemble import HistGradientBoostingClassifier
        self.xgb_model = HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_depth=4,
            random_state=42
        )
        self.is_xgb_trained = False
        
    def _fmodel(self, params, buffers, x):
        return functional_call(self.base_model, (params, buffers), (x,))
        
    def lstm_vmap_forward(self, x):
        # x shape: (batch_size, n_steps, n_features)
        vmap_f = torch.vmap(self._fmodel, in_dims=(0, 0, None))
        return vmap_f(self.params, self.buffers, x)

    def compute_lstm_loss(self, x, y):
        def single_loss(params, buffers, x, y):
            pred = self._fmodel(params, buffers, x)
            return ((pred - y) ** 2).mean()
            
        vmap_loss_fn = torch.vmap(single_loss, in_dims=(0, 0, None, None))
        losses = vmap_loss_fn(self.params, self.buffers, x, y)
        return losses
        
    def get_lstm_parameters(self):
        return list(self.params.values())

    def _extract_xgb_features(self, X_seq_np):
        # X_seq_np shape: (batch_size, n_steps, n_features)
        batch_size = X_seq_np.shape[0]
        # features: n_steps + 5 additional stats
        features = np.zeros((batch_size, X_seq_np.shape[1] + 5))
        for i in range(batch_size):
            seq = X_seq_np[i, :, 0] # assuming single feature TGAP_R
            feat_list = list(seq)
            
            std_4w = np.std(seq[-4:]) if len(seq) >= 4 else 0
            std_12w = np.std(seq[-12:]) if len(seq) >= 12 else 0
            std_all = np.std(seq)
            
            peak = np.maximum.accumulate(seq)
            drawdowns = peak - seq
            max_dd = np.max(drawdowns)
            
            momentum = seq[-1] - seq[-2] if len(seq) >= 2 else 0
            
            features[i] = np.array(feat_list + [std_4w, std_12w, std_all, max_dd, momentum])
            
        return features

    def train_xgb(self, X_seq_np, Y_seq_np):
        print("XGB: Extracting features...")
        features = self._extract_xgb_features(X_seq_np)
        print(f"XGB: Features shape {features.shape}, mapping targets...")
        target = (Y_seq_np[:, 0] > 0).astype(int)
        
        print("XGB: Fitting model...")
        self.xgb_model.fit(features, target)
        print("XGB: Model fitted.")
        self.is_xgb_trained = True
        
    def predict_hybrid(self, x_np, weight_lstm=0.4, weight_xgb=0.6):
        """
        Predicts 1 (Up), -1 (Down), or 0 (Neutral) based on hybrid ensemble.
        """
        x_t = torch.from_numpy(x_np).to(self.device)
        self.base_model.eval()
        
        with torch.no_grad():
            lstm_preds = self.lstm_vmap_forward(x_t) # (100, batch_size, 1)
            # average over ensemble
            lstm_mean = lstm_preds.mean(dim=0).cpu().numpy() # (batch_size, 1)
            
        lstm_sign = np.where(lstm_mean > 0, 1, np.where(lstm_mean < 0, -1, 0))
        
        if self.is_xgb_trained:
            features = self._extract_xgb_features(x_np)
            xgb_prob = self.xgb_model.predict_proba(features)[:, 1] # prob of class 1 (Up)
            # Map prob back to sign
            xgb_sign = np.where(xgb_prob > 0.5, 1, -1)
        else:
            xgb_sign = np.zeros_like(lstm_sign)
            
        # Combine
        combined_score = (weight_lstm * lstm_sign.squeeze(-1)) + (weight_xgb * xgb_sign)
        
        final_sign = np.where(combined_score > 0, 1, np.where(combined_score < 0, -1, 0))
        return final_sign

