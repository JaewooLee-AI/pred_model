import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import json
import warnings
warnings.filterwarnings('ignore')

def run_shap_pruning():
    print("Loading KOSPI V1 Features for SHAP Pruning...")
    df = pd.read_csv('../outputs/KOSPI_V1_Features.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    
    # We only train SHAP on Track B (2007 onwards) where M2000 features are available
    # The actual date M2000 starts is around 2007-12, but we can just dropna on M2000 features
    target_col = 'Target_TBM'
    
    all_features = [c for c in df.columns if ('_Frac' in c or 'Spread_' in c or 'Vol_' in c) and c != target_col]
    
    # Drop NaNs
    train_df = df.dropna(subset=[target_col] + all_features)
    print(f"Data available for Track B SHAP pruning: {len(train_df)} rows")
    
    if len(train_df) == 0:
        print("Not enough data for Track B SHAP pruning.")
        return
        
    X = train_df[all_features]
    y = train_df[target_col]
    
    # Train full model
    spw = len(y[y == 0]) / len(y[y == 1]) if len(y[y == 1]) > 0 else 1.0
    model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, scale_pos_weight=spw, random_state=42)
    model.fit(X, y)
    
    # Calculate SHAP values
    print("Calculating SHAP values...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame({'Feature': all_features, 'Mean_Abs_SHAP': mean_abs_shap})
    shap_df = shap_df.sort_values('Mean_Abs_SHAP', ascending=False).reset_index(drop=True)
    
    # Drop bottom 30% features (retain top 70%)
    keep_ratio = 0.7
    keep_count = max(1, int(len(shap_df) * keep_ratio))
    
    pruned_features = shap_df['Feature'].iloc[:keep_count].tolist()
    
    print(f"Original feature count: {len(all_features)}")
    print(f"Pruned feature count: {len(pruned_features)}")
    
    with open('kospi_v1_pruned_track_b.json', 'w') as f:
        json.dump(pruned_features, f)
        
    print("Saved pruned feature list to kospi_v1_pruned_track_b.json")

if __name__ == '__main__':
    run_shap_pruning()
