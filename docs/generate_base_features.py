import argparse
import time
import numpy as np
import pandas as pd
import torch
from data_pipeline import load_and_preprocess_data, get_training_data
from models import HybridEnsemble

def generate_features_for_dataset(input_file, horizons, out_filename):
    print(f"\n--- Generating features for {input_file} ---")
    df_week, X_features, Y_features = load_and_preprocess_data(input_file)
    target_idx = 3 # TGAP
    
    device = torch.device('mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Using device: {device}")
    
    # Store results
    results_df = pd.DataFrame(index=df_week.index)
    results_df['Close'] = df_week['Close']
    
    for h in horizons:
        print(f"\n>> Processing Horizon F{h}...")
        
        n_steps = h
        n_futures = 50
        X_seq, Y_seq = get_training_data(X_features, Y_features, n_steps, n_futures)
        
        # We need to map X_seq back to Dates.
        # X_seq[i] ends at df_week.index[i + n_steps - 1].
        # The target for X_seq[i] is at df_week.index[i + n_steps + n_futures - 1].
        
        # Get ALL possible X sequences, even if Y is unknown
        X_seq_all = []
        for i in range(len(X_features) - n_steps + 1):
            X_seq_all.append(X_features[i : i + n_steps])
        X_seq_all = np.array(X_seq_all)
        
        # We only use sequences with known Y for training
        train_size = min(450, len(X_seq))
        
        ensemble = HybridEnsemble(n_models=100, n_steps=n_steps, n_features=1, device=device)
        
        # Train LSTM
        optimizer = torch.optim.Adam(ensemble.get_lstm_parameters(), lr=0.001)
        X_train_t = torch.from_numpy(X_seq[:train_size]).to(device)
        Y_train_t = torch.from_numpy(Y_seq[:train_size, [target_idx]]).to(device)
        
        print("Training LSTM...")
        for epoch in range(10):  # 10 epochs for speed
            optimizer.zero_grad()
            losses = ensemble.compute_lstm_loss(X_train_t, Y_train_t)
            loss = losses.sum()
            loss.backward()
            optimizer.step()
            
        print("Training XGBoost...")
        ensemble.train_xgb(X_seq[:train_size], Y_seq[:train_size, [target_idx]])
        
        print("Generating ensemble predictions for ALL sequences...")
        # Predict on ALL sequences (train + test + future) to generate the feature column
        # We want the probability / confidence score (percentage of models voting UP)
        # However, predict_hybrid currently returns +1 or -1 based on the weighted sum.
        # Let's extract the raw vote percentage.
        
        # We can just use predict_hybrid and count how many +1s? 
        # Let's modify models.py or just use the prediction.
        
        preds = ensemble.predict_hybrid(X_seq, weight_lstm=0.4, weight_xgb=0.6)
        # preds is +1 or -1. Let's map it to 100 or 0 for now as a baseline, 
        # OR we can get the continuous probability if we write a custom func.
        print("Generating ensemble predictions for ALL sequences...")
        
        with torch.no_grad():
            lstm_preds = ensemble.lstm_vmap_forward(torch.from_numpy(X_seq_all).to(device)).squeeze(-1) # shape: (100, batch)
            lstm_votes = (lstm_preds > 0).float().mean(dim=0).cpu().numpy() # percentage of LSTMs voting up
            
        xgb_features = ensemble._extract_xgb_features(X_seq_all)
        xgb_preds = ensemble.xgb_model.predict_proba(xgb_features)[:, 1]
        
        # Combined confidence score (0 to 100)
        hybrid_score = (0.4 * lstm_votes + 0.6 * xgb_preds) * 100
        
        # The prediction for sequence `i` is for target index `i + n_steps + n_futures - 1`
        # Some targets fall inside df_week.index, some are in the future.
        target_indices = np.arange(len(hybrid_score)) + n_steps + n_futures - 1
        
        pred_dates = []
        last_date = df_week.index[-1]
        for idx in target_indices:
            if idx < len(df_week.index):
                pred_dates.append(df_week.index[idx])
            else:
                weeks_ahead = idx - len(df_week.index) + 1
                pred_dates.append(last_date + pd.Timedelta(days=7 * weeks_ahead))
                
        pred_dates = pd.DatetimeIndex(pred_dates)
        
        temp_df = pd.DataFrame({f'F{h}': hybrid_score}, index=pred_dates)
        results_df = results_df.join(temp_df, how='outer')
        
    print(f"\nSaving to {out_filename}")
    results_df.to_csv(out_filename)
    return results_df

if __name__ == "__main__":
    horizons = [6, 12, 18, 24]
    
    # Generate for M1980
    generate_features_for_dataset('^spx_d_1980.csv', horizons, 'SP500_M1980_Expanded.csv')
    
    # Generate for M2000
    generate_features_for_dataset('^spx_d_2000.csv', horizons, 'SP500_M2000_Expanded.csv')
    
    print("Feature generation complete!")
