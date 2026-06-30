import os
import argparse
import time
import numpy as np
import pandas as pd
import torch
import vectorbt as vbt
from numba import njit

from data_pipeline import load_and_preprocess_data, get_training_data
from models import HybridEnsemble

@njit
def compute_martingale_sizing(success_array):
    """
    Translates the legacy martingale logic for vectorbt sizing.
    success_array: 1 if prediction == actual direction, else 0
    """
    n = len(success_array)
    sizes = np.ones(n, dtype=np.float64)
    s_count = 1
    before_result = 1
    
    for i in range(n):
        t_result = success_array[i]
        
        # Legacy logic mapped exactly (with the bug fixed so s_count actually changes)
        if before_result == 1 and t_result == 1:
            if s_count > 1:
                s_count -= 1
        elif before_result == 1 and t_result == 0:
            s_count += 1
        elif before_result == 0 and t_result == 0:
            s_count += 1
        else:
            s_count = 1
            
        sizes[i] = s_count
        before_result = t_result
        
    return sizes

def run_backtest(args):
    print(f"Loading data from {args.input}...")
    df_week, X_features, Y_features = load_and_preprocess_data(args.input)
    
    # 0: Close, 1: Open, 2: BGAP, 3: TGAP, 4: BGAP_R, 5: TGAP_R
    target_idx = 3 # TGAP matches original result[4] if DDD was 0
    
    n_samples = X_features.shape[0]
    n_steps = args.horizon
    n_futures = 1 # We predict the next step in walk-forward
    
    # Generate rolling sequences
    X_seq, Y_seq = get_training_data(X_features, Y_features, n_steps, n_futures)
    
    print(f"Created {X_seq.shape[0]} sequences of length {n_steps}.")
    
    # Setup PyTorch Device
    device = torch.device('mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")
    
    ensemble = HybridEnsemble(n_models=args.ensemble_size, n_steps=n_steps, n_features=1, device=device)
    
    # Walk-forward optimization setup
    # To avoid looping 1500 times, we'll do a simplified expanding window or rolling window
    # For speed in this demo, let's train on the first 450 weeks, then predict the rest.
    # The original script trained repeatedly. With VMAP, we can train extremely fast.
    
    train_size = min(450, X_seq.shape[0] // 2)
    
    print("Training Hybrid Ensemble...")
    start_time = time.time()
    
    # 1. Train LSTM
    optimizer = torch.optim.Adam(ensemble.get_lstm_parameters(), lr=0.001)
    
    X_train_t = torch.from_numpy(X_seq[:train_size]).to(device)
    Y_train_t = torch.from_numpy(Y_seq[:train_size, [target_idx]]).to(device)
    
    for epoch in range(args.epochs):
        print(f"Epoch {epoch} starting...")
        optimizer.zero_grad()
        losses = ensemble.compute_lstm_loss(X_train_t, Y_train_t)
        print(f"Computed losses, shape: {losses.shape}")
        loss = losses.sum()
        print(f"Loss sum computed: {loss.item()}")
        loss.backward()
        print(f"Backward complete")
        optimizer.step()
        print(f"Optimizer step complete")
        
    print("LSTM training finished.")
    # 2. Train XGBoost
    print("Training XGBoost...")
    ensemble.train_xgb(X_seq[:train_size], Y_seq[:train_size, [target_idx]])
    
    print(f"Training completed in {time.time() - start_time:.2f} seconds.")
    
    # Predict the remaining timeline
    print("Generating predictions...")
    test_X = X_seq[train_size:]
    test_Y = Y_seq[train_size:, target_idx]
    
    preds = ensemble.predict_hybrid(test_X, weight_lstm=args.weight_lstm, weight_xgb=args.weight_xgb)
    
    # Actual direction
    actual_dir = np.where(test_Y > 0, 1, np.where(test_Y < 0, -1, 0))
    
    # Calculate success mask
    success_array = (preds == actual_dir).astype(int)
    
    # Calculate vectorbt sizing
    sizes = compute_martingale_sizing(success_array)
    
    # Build vectorbt Portfolio
    # We create a price series matching the test timeline
    price_series = df_week['Close'].iloc[train_size + n_steps + n_futures - 1:]
    
    if len(price_series) > len(preds):
        price_series = price_series.iloc[:len(preds)]
        
    entries = preds == 1
    exits = preds == -1
    
    # VectorBT Portfolio
    pf = vbt.Portfolio.from_signals(
        price_series,
        entries,
        exits,
        size=sizes,
        size_type='amount',
        init_cash=10000,
        freq='W'
    )
    
    print("\n=== Backtest Results ===")
    from sklearn.metrics import roc_auc_score
    try:
        auc = roc_auc_score(actual_dir == 1, preds == 1)
        print(f"ROC-AUC (Directional): {auc:.4f}")
    except ValueError:
        print("ROC-AUC: Could not calculate (only one class in target).")
        
    print(pf.stats())
    
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="../datasets/^spx_d_1980.csv", help="Input CSV file")
    parser.add_argument("--horizon", type=int, default=12, help="Forecast horizon (n_steps), e.g., 12 or 24")
    parser.add_argument("--ensemble-size", type=int, default=100, help="Number of LSTM models in the vmap ensemble")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--weight-lstm", type=float, default=0.4, help="Weight for LSTM in hybrid voting")
    parser.add_argument("--weight-xgb", type=float, default=0.6, help="Weight for XGBoost in hybrid voting")
    args = parser.parse_args()
    
    run_backtest(args)

