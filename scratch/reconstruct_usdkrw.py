import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import TimeSeriesSplit
from sklearn.linear_model import Ridge, BayesianRidge, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import warnings
warnings.filterwarnings('ignore')

def main():
    base_dir = "/Users/jwlee/project/pred_model"
    raw_path = os.path.join(base_dir, "archive", "v3", "models", "분석용", "USDKRW.csv")
    
    if not os.path.exists(raw_path):
        print(f"[ERROR] Raw archive file not found at: {raw_path}")
        return
        
    df = pd.read_csv(raw_path)
    
    # 1. Date clean & format
    df['Date'] = df['Date'].str.replace('.', '-')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values(by='Date').reset_index(drop=True)
    
    # Define features to use for predicting Close
    feature_cols = [
        'USDKRW_M1980_F12', 'USDKRW_M1980_F24', 'USDKRW_M1980_F6',
        'USDKRW_M2000_F12', 'USDKRW_M2000_F24', 'USDKRW_M2000_F6',
        'USDKRW_M1980_VOL4_F6'
    ]
    
    # Check nulls in features
    for col in feature_cols:
        if df[col].isna().sum() > 0:
            df[col] = df[col].ffill().bfill() # Clean any occasional missing inputs
            
    # Split Train (has Close) and Target (Missing Close)
    train_mask = df['USDKRW_Close'].notna()
    target_mask = df['USDKRW_Close'].isna()
    
    train_df = df[train_mask].copy()
    target_df = df[target_mask].copy()
    
    X = train_df[feature_cols]
    y = train_df['USDKRW_Close']
    X_target = target_df[feature_cols]
    
    print(f"Train Dataset: {len(X)} rows")
    print(f"Target Imputation Dataset: {len(X_target)} rows")
    
    # 2. Time-Series Cross Validation for Model Evaluation
    tscv = TimeSeriesSplit(n_splits=5)
    
    models = {
        'Ridge': make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        'BayesianRidge': make_pipeline(StandardScaler(), BayesianRidge()),
        'ElasticNet': make_pipeline(StandardScaler(), ElasticNet(alpha=0.1, l1_ratio=0.5)),
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42),
        'LightGBM': LGBMRegressor(n_estimators=50, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1)
    }
    
    model_scores = {name: [] for name in models.keys()}
    
    print("\nRunning TimeSeries CV to measure Out-Of-Sample prediction accuracy...")
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_tr, y_tr = X.iloc[train_idx], y.iloc[train_idx]
        X_va, y_va = X.iloc[val_idx], y.iloc[val_idx]
        
        for name, model in models.items():
            model.fit(X_tr, y_tr)
            preds = model.predict(X_va)
            rmse = np.sqrt(mean_squared_error(y_va, preds))
            model_scores[name].append(rmse)
            
    # Compute mean OOS RMSE
    mean_rmse = {name: np.mean(scores) for name, scores in model_scores.items()}
    print("\n--- Model Validation OOS RMSE ---")
    for name, score in sorted(mean_rmse.items(), key=lambda x: x[1]):
        print(f"{name:15}: RMSE {score:.4f}")
        
    # Calculate inverse RMSE weights for stacking
    sum_inv_rmse = sum(1.0 / mean_rmse[name] for name in models.keys())
    weights = {name: (1.0 / mean_rmse[name]) / sum_inv_rmse for name in models.keys()}
    print("\n--- Stacking Ensemble Weights ---")
    for name, w in weights.items():
        print(f"{name:15}: {w:.4%}")
        
    # 3. Fit on ALL historical data and predict missing future rows
    final_preds = {name: None for name in models.keys()}
    for name, model in models.items():
        model.fit(X, y)
        final_preds[name] = model.predict(X_target)
        
    # Blend target predictions using weights
    ensemble_preds = np.zeros(len(X_target))
    for name, w in weights.items():
        ensemble_preds += final_preds[name] * w
        
    # 4. Fill missing values in dataframe
    df.loc[target_mask, 'USDKRW_Close'] = ensemble_preds
    
    # 5. Output reconstructed file
    rebuilt_dir = os.path.join(base_dir, "data", "rebuilt")
    os.makedirs(rebuilt_dir, exist_ok=True)
    rebuilt_out_path = os.path.join(rebuilt_dir, "USDKRW.csv")
    
    # Save with clean Date format matching original
    df_out = df.copy()
    df_out['Date'] = df_out['Date'].dt.strftime('%Y.%m.%d').str.replace('.0', '.')
    df_out.to_csv(rebuilt_out_path, index=False)
    print(f"\n[SUCCESS] Saved reconstructed USDKRW dataset to: {rebuilt_out_path}")
    
    # 6. Save PNG Visualization
    plt.style.use('dark_background')
    plt.figure(figsize=(15, 7))
    
    # Slice the last 150 weeks of history + 50 weeks of future for visual clarity
    plot_df = df.iloc[-200:].copy()
    
    # Plot historical actuals
    hist_df = plot_df[plot_df['Date'] < target_df['Date'].min()]
    plt.plot(hist_df['Date'], hist_df['USDKRW_Close'], label='Historical USDKRW Close (Actual)', color='#ffffff', linewidth=2.5)
    
    # Plot reconstructed forecast
    fut_df = plot_df[plot_df['Date'] >= target_df['Date'].min()]
    plt.plot(fut_df['Date'], fut_df['USDKRW_Close'], label='Reconstructed USDKRW (Ensemble Forecast)', color='#e74c3c', linestyle='--', linewidth=2.5)
    
    # Shading the prediction area
    plt.axvspan(target_df['Date'].min(), target_df['Date'].max(), color='#e74c3c', alpha=0.1, label='Imputed Forecast Zone')
    plt.axvline(target_df['Date'].min(), color='#ff7f0e', linestyle=':', label='Forecast Start Border')
    
    plt.title('USDKRW Exchange Rate Imputation & Reconstructed Trend Forecast', fontsize=14, fontweight='bold', pad=15)
    plt.ylabel('Exchange Rate (KRW)', fontsize=12)
    plt.grid(True, color='#444444', linestyle=':', alpha=0.5)
    plt.legend(loc='upper left', fontsize=10)
    
    plt.tight_layout()
    chart_path = os.path.join(base_dir, "pipeline", "usdkrw", "outputs", "usdkrw_reconstruction_trend.png")
    os.makedirs(os.path.dirname(chart_path), exist_ok=True)
    plt.savefig(chart_path, dpi=300)
    print(f"Saved reconstruction chart to: {chart_path}")
    
    # Copy to artifacts directory
    artifact_chart = "/Users/jwlee/.gemini/antigravity/brain/10287b85-9d07-429d-a7c6-92ea1f805776/usdkrw_reconstruction_trend.png"
    import shutil
    shutil.copy(chart_path, artifact_chart)
    print(f"Copied chart to artifact path: {artifact_chart}")

if __name__ == "__main__":
    main()
