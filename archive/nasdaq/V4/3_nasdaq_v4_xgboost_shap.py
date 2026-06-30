import pandas as pd
import numpy as np
import xgboost as xgb
import shap
from sklearn.model_selection import TimeSeriesSplit

def main():
    df = pd.read_csv('outputs/nasdaq_v4_labeled.csv', index_col='Date', parse_dates=True)
    
    # Filter out unlabeled rows (e.g. unknown future)
    train_df = df.dropna(subset=['Target_Regime']).copy()
    train_df['Target_Regime'] = train_df['Target_Regime'].astype(int)
    
    # Define initial features
    features = [
        'NASDAQ_M1980_F24', 'NASDAQ_M1980_F12', 'NASDAQ_M1980_F6', 'NASDAQ_M1980_VOL4_F6',
        'NASDAQ_M2000_F24', 'NASDAQ_M2000_F12', 'NASDAQ_M2000_F6',
        'Is_Post_2007',
        'Spread_M1980_F12_F6', 'Spread_M1980_F24_F12',
        'Spread_M2000_F12_F6', 'Spread_M2000_F24_F12',
        'Spread_Consensus_F12',
        'Vol_Delta_4W', 'DMA_50', 'RSI_14', 'BB_Width_20'
    ]
    
    X = train_df[features]
    y = train_df['Target_Regime']
    
    print("Training initial XGBoost model (Multi-Class)...")
    # Multi-class classification (0=Bear, 1=Bull, 2=Sideways)
    model = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    
    model.fit(X, y)
    
    print("Calculating SHAP values for pruning...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    # For multiclass, shap_values is a list of arrays, one per class.
    # We average the absolute SHAP values across all samples and all classes.
    if isinstance(shap_values, list):
        mean_abs_shap = np.zeros(X.shape[1])
        for c in range(len(shap_values)):
            mean_abs_shap += np.abs(shap_values[c]).mean(axis=0)
        mean_abs_shap /= len(shap_values)
    else:
        # In newer SHAP versions or certain objectives it might return a 3D array (samples, features, classes)
        if len(shap_values.shape) == 3:
            mean_abs_shap = np.abs(shap_values).mean(axis=0).mean(axis=1)
        else:
            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            
    shap_df = pd.DataFrame({
        'Feature': features,
        'Importance': mean_abs_shap
    }).sort_values('Importance', ascending=False)
    
    # Drop bottom 20%
    drop_count = int(len(features) * 0.2)
    dropped_features = shap_df.tail(drop_count)['Feature'].tolist()
    print(f"Dropping bottom 20% features: {dropped_features}")
    
    final_features = shap_df.head(len(features) - drop_count)['Feature'].tolist()
    print(f"Final Features ({len(final_features)}): {final_features}")
    
    # Retrain final model
    X_final = train_df[final_features]
    model_final = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        n_estimators=150,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    model_final.fit(X_final, y)
    
    # Save
    model_final.save_model('models/nasdaq_v4_xgboost.json')
    with open('models/final_features.txt', 'w') as f:
        for feat in final_features:
            f.write(feat + '\n')
            
    print("Final model trained and saved to models/nasdaq_v4_xgboost.json")

if __name__ == '__main__':
    main()
