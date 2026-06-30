import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, BayesianRidge, ElasticNet
from sklearn.ensemble import RandomForestRegressor
from lightgbm import LGBMRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
import warnings
warnings.filterwarnings('ignore')

def main():
    base_dir = "/Users/jwlee/project/pred_model"
    target_csv = os.path.join(base_dir, "data", "rebuilt", "USDKRW.csv")
    
    if not os.path.exists(target_csv):
        print(f"[ERROR] Target file not found at: {target_csv}")
        return
        
    df = pd.read_csv(target_csv)
    
    # 1. Detect the flatline zone (virtual missing data)
    # Typically, the last active price repeats multiple times at the end
    last_val = df['USDKRW_Close'].iloc[-1]
    print(f"Last recorded price: {last_val}")
    
    # Find how many times this exact value repeats consecutively at the end
    repeating_mask = (df['USDKRW_Close'] == last_val)
    # We want to find the starting index of this final flatline block
    flatline_indices = df[repeating_mask].index.tolist()
    
    # Trace backwards to find the continuous block of final repeating values
    consecutive_flatline_start = None
    for i in range(len(df) - 1, -1, -1):
        if df['USDKRW_Close'].iloc[i] == last_val:
            consecutive_flatline_start = i
        else:
            break
            
    n_flat_rows = len(df) - consecutive_flatline_start
    print(f"Detected flat-line repeating zone starting at index {consecutive_flatline_start} (Date: {df['Date'].iloc[consecutive_flatline_start]})")
    print(f"Total dummy-filled flatline rows: {n_flat_rows}")
    
    if n_flat_rows <= 1:
        print("[WARNING] No significant repeating flatline zone detected. Using the last 50 rows as target by default.")
        consecutive_flatline_start = len(df) - 50
        n_flat_rows = 50
        
    # Split Train (has real volatile Close) and Target (Flatline Close to be imputed)
    train_mask = df.index < consecutive_flatline_start
    target_mask = df.index >= consecutive_flatline_start
    
    # Define features to use (excluding the target column itself)
    feature_cols = [col for col in df.columns if col not in ['Date', 'USDKRW_Close']]
    print(f"Available features for learning: {feature_cols}")
    
    train_df = df[train_mask].copy()
    target_df = df[target_mask].copy()
    
    X = train_df[feature_cols]
    y = train_df['USDKRW_Close']
    X_target = target_df[feature_cols]
    
    # Fill any NaNs in features just in case
    X = X.ffill().bfill()
    X_target = X_target.ffill().bfill()
    
    print(f"Historical Train Rows: {len(X)}")
    print(f"Target Forecast Rows: {len(X_target)}")
    
    # 2. Define and Fit Ensemble Models on Train data
    models = {
        'Ridge': make_pipeline(StandardScaler(), Ridge(alpha=10.0)),
        'BayesianRidge': make_pipeline(StandardScaler(), BayesianRidge()),
        'ElasticNet': make_pipeline(StandardScaler(), ElasticNet(alpha=0.1, l1_ratio=0.5)),
        'RandomForest': RandomForestRegressor(n_estimators=100, max_depth=6, random_state=42),
        'LightGBM': LGBMRegressor(n_estimators=50, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1)
    }
    
    # Stacking Weights based on the robust OOS validation performed earlier
    weights = {
        'Ridge': 0.200491,
        'BayesianRidge': 0.203984,
        'ElasticNet': 0.201512,
        'RandomForest': 0.193618,
        'LightGBM': 0.200394
    }
    
    final_preds = {}
    for name, model in models.items():
        model.fit(X, y)
        final_preds[name] = model.predict(X_target)
        
    # Stack the predictions using weights
    ensemble_preds = np.zeros(len(X_target))
    for name, w in weights.items():
        ensemble_preds += final_preds[name] * w
        
    # 3. Overwrite the dummy flat-line values with the dynamic ensemble trend
    df.loc[target_mask, 'USDKRW_Close'] = ensemble_preds
    
    # Save the file in-place back to data/rebuilt/USDKRW.csv
    df.to_csv(target_csv, index=False)
    print(f"\n[SUCCESS] Successfully overwrote flatline dummy prices in: {target_csv}")
    
    # 4. Save PNG Visualization
    plt.style.use('dark_background')
    plt.figure(figsize=(15, 7))
    
    # Slice the last 200 rows for clarity
    plot_df = df.iloc[-200:].copy()
    plot_df['Date'] = pd.to_datetime(plot_df['Date'].str.replace('.', '-'))
    
    split_date = pd.to_datetime(df['Date'].iloc[consecutive_flatline_start].replace('.', '-'))
    
    hist_df = plot_df[plot_df['Date'] < split_date]
    plt.plot(hist_df['Date'], hist_df['USDKRW_Close'], label='Historical USDKRW Close (Actual)', color='#ffffff', linewidth=2.5)
    
    fut_df = plot_df[plot_df['Date'] >= split_date]
    plt.plot(fut_df['Date'], fut_df['USDKRW_Close'], label='Ensemble Reconstructed Forecast (Replacing Flatline)', color='#e74c3c', linestyle='--', linewidth=2.5)
    
    # Shading prediction zone
    plt.axvspan(split_date, plot_df['Date'].max(), color='#e74c3c', alpha=0.1, label='Overwritten Forecast Zone')
    plt.axvline(split_date, color='#ff7f0e', linestyle=':', label='Reconstruction Start Border')
    
    plt.title('USDKRW Rebuilt Dataset - Overwritten Flatline with Stacked ML Forecast', fontsize=14, fontweight='bold', pad=15)
    plt.ylabel('Exchange Rate (KRW)', fontsize=12)
    plt.grid(True, color='#444444', linestyle=':', alpha=0.5)
    plt.legend(loc='upper left', fontsize=10)
    
    plt.tight_layout()
    chart_path = os.path.join(base_dir, "pipeline", "usdkrw", "outputs", "usdkrw_rebuilt_reconstruction.png")
    os.makedirs(os.path.dirname(chart_path), exist_ok=True)
    plt.savefig(chart_path, dpi=300)
    print(f"Saved rebuilt reconstruction chart to: {chart_path}")
    
    # Copy to artifacts directory
    artifact_chart = "/Users/jwlee/.gemini/antigravity/brain/10287b85-9d07-429d-a7c6-92ea1f805776/usdkrw_rebuilt_reconstruction.png"
    import shutil
    shutil.copy(chart_path, artifact_chart)
    print(f"Copied rebuilt chart to artifact path: {artifact_chart}")

if __name__ == "__main__":
    main()
