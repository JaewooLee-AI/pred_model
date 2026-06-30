import pandas as pd
import numpy as np
import xgboost as xgb
import shap

def main():
    df = pd.read_csv('outputs/nasdaq_v3_labeled.csv', index_col='Date', parse_dates=True)
    
    # Define feature list
    features = [
        'NASDAQ_M1980_F24', 'NASDAQ_M1980_F12', 'NASDAQ_M1980_F6', 'NASDAQ_M1980_VOL4_F6',
        'NASDAQ_M2000_F24', 'NASDAQ_M2000_F12', 'NASDAQ_M2000_F6',
        'Is_Post_2007',
        'Spread_M1980_F12_F6', 'Spread_M1980_F24_F12',
        'Spread_M2000_F12_F6', 'Spread_M2000_F24_F12',
        'Spread_Consensus_F12',
        'Vol_Delta_4W', 'DMA_50', 'RSI_14', 'BB_Width_20'
    ]
    
    # Train only where Target_Regime is known
    train_df = df.dropna(subset=['Target_Regime']).copy()
    X_train = train_df[features]
    y_train = train_df['Target_Regime']
    
    # Initial Model Training
    print("Training initial XGBoost model...")
    model = xgb.XGBClassifier(
        n_estimators=200,
        max_depth=4,
        learning_rate=0.05,
        objective='binary:logistic',
        tree_method='hist',
        random_state=42
    )
    model.fit(X_train, y_train)
    
    # SHAP Feature Pruning
    print("Calculating SHAP values for pruning...")
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_train)
    
    # Calculate mean absolute SHAP values per feature
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    shap_df = pd.DataFrame({'Feature': features, 'SHAP_Importance': mean_abs_shap})
    shap_df = shap_df.sort_values(by='SHAP_Importance', ascending=True)
    
    # Drop bottom 20%
    drop_count = int(len(features) * 0.2)
    features_to_drop = shap_df.head(drop_count)['Feature'].tolist()
    print(f"Dropping bottom 20% features: {features_to_drop}")
    
    final_features = [f for f in features if f not in features_to_drop]
    print(f"Final Features ({len(final_features)}): {final_features}")
    
    # Final Model Training
    X_train_final = train_df[final_features]
    
    final_model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        objective='binary:logistic',
        tree_method='hist',
        random_state=42
    )
    final_model.fit(X_train_final, y_train)
    
    # Save the final model and features list
    final_model.save_model('models/nasdaq_v3_xgboost.json')
    
    with open('models/final_features.txt', 'w') as f:
        for feat in final_features:
            f.write(feat + '\n')
            
    print("Final model trained and saved to models/nasdaq_v3_xgboost.json")

if __name__ == '__main__':
    main()
