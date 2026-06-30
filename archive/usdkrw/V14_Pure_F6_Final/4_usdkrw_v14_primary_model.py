import pandas as pd
import numpy as np
import xgboost as xgb
import shap
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

def main():
    df = pd.read_csv('outputs/usdkrw_v14_labeled.csv', index_col='Date', parse_dates=True)
    
    train_df = df.dropna(subset=['Primary_Target']).copy()
    train_df['Primary_Target'] = train_df['Primary_Target'].astype(int)
    
    features = [
        'USDKRW_M1980_F24', 'USDKRW_M1980_F12', 'USDKRW_M1980_F6', 'USDKRW_M1980_VOL4_F6',
        'USDKRW_M2000_F24', 'USDKRW_M2000_F12', 'USDKRW_M2000_F6',
        'Spread_M1980_F12_F6', 'Spread_M1980_F24_F12',
        'Spread_M2000_F12_F6', 'Spread_M2000_F24_F12',
        'Spread_Consensus_F12', 'Vol_Ratio_F6', 'Dist_KAMA'
    ]
    
    X = train_df[features].fillna(0) # In case any NaNs remain in spreads
    y = train_df['Primary_Target']
    
    # 1. Base Trend Model (Linear)
    print("Training Base Trend (Linear) Model...")
    linear_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    linear_model.fit(X, y)
    
    # Predict base probabilities for all rows (including future) to use as features
    X_all = df[features].fillna(0)
    linear_probs_all = linear_model.predict_proba(X_all)
    df['Linear_Prob_0'] = linear_probs_all[:, 0]
    df['Linear_Prob_1'] = linear_probs_all[:, 1]
    df['Linear_Prob_2'] = linear_probs_all[:, 2]
    
    # Update X to include linear features
    hybrid_features = features + ['Linear_Prob_0', 'Linear_Prob_1', 'Linear_Prob_2']
    X_train_hybrid = df.dropna(subset=['Primary_Target'])[hybrid_features].fillna(0)
    
    # Sample Weights: Give higher weight (x2) to data post-2020 to capture recent extreme volatility
    sample_weights = np.where(train_df.index >= '2020-01-01', 2.0, 1.0)
    
    # 2. Residual / Non-linear Model (XGBoost)
    print("Training Primary XGBoost Model (Hybrid)...")
    xgb_model = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    xgb_model.fit(X_train_hybrid, y, sample_weight=sample_weights)
    
    # SHAP Pruning
    print("Calculating SHAP values...")
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_train_hybrid)
    
    if isinstance(shap_values, list):
        mean_abs_shap = np.zeros(X_train_hybrid.shape[1])
        for c in range(len(shap_values)):
            mean_abs_shap += np.abs(shap_values[c]).mean(axis=0)
        mean_abs_shap /= len(shap_values)
    else:
        if len(shap_values.shape) == 3:
            mean_abs_shap = np.abs(shap_values).mean(axis=0).mean(axis=1)
        else:
            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            
    shap_df = pd.DataFrame({'Feature': hybrid_features, 'Importance': mean_abs_shap})
    shap_df = shap_df.sort_values('Importance', ascending=False)
    
    # Drop bottom 20%
    drop_count = int(len(hybrid_features) * 0.2)
    dropped = shap_df.tail(drop_count)['Feature'].tolist()
    print(f"Dropping bottom 20% features: {dropped}")
    
    final_hybrid_features = shap_df.head(len(hybrid_features) - drop_count)['Feature'].tolist()
    print(f"Final Features ({len(final_hybrid_features)}): {final_hybrid_features}")
    
    # Retrain final XGBoost
    X_train_final = X_train_hybrid[final_hybrid_features].fillna(0)
    xgb_final = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=3,
        n_estimators=150,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42
    )
    xgb_final.fit(X_train_final, y, sample_weight=sample_weights)
    
    # Save the base linear model and XGBoost model
    import joblib
    joblib.dump(linear_model, 'models/usdkrw_v14_linear.pkl')
    xgb_final.save_model('models/usdkrw_v14_xgboost.json')
    
    with open('models/final_features.txt', 'w') as f:
        for feat in final_hybrid_features:
            f.write(feat + '\n')
            
    # Predict for all rows (including future) to create Primary_Signal
    X_all_final = df[final_hybrid_features].fillna(0)
    primary_probs = xgb_final.predict_proba(X_all_final)
    
    df['Primary_Prob_Bear'] = primary_probs[:, 0]
    df['Primary_Prob_Bull'] = primary_probs[:, 1]
    df['Primary_Prob_Side'] = primary_probs[:, 2]
    
    # Primary Signal: 1 if Bull prob > Bear prob AND Bull prob > 0.4, else 0
    df['Primary_Signal'] = ((df['Primary_Prob_Bull'] > df['Primary_Prob_Bear']) & (df['Primary_Prob_Bull'] > 0.4)).astype(int)
    
    df.to_csv('outputs/usdkrw_v14_primary_inferred.csv')
    print("Primary model training and inference complete. Saved to outputs/usdkrw_v14_primary_inferred.csv")

if __name__ == '__main__':
    main()
