import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import joblib

def prune_and_train(X_train, y_train, feature_list, model_name):
    print(f"Training Initial {model_name} XGBoost Model...")
    xgb_model = xgb.XGBClassifier(
        objective='multi:softprob', num_class=3, n_estimators=100,
        max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42
    )
    xgb_model.fit(X_train, y_train)
    
    print("Calculating SHAP values...")
    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_train)
    
    if isinstance(shap_values, list):
        mean_abs_shap = np.zeros(X_train.shape[1])
        for c in range(len(shap_values)):
            mean_abs_shap += np.abs(shap_values[c]).mean(axis=0)
        mean_abs_shap /= len(shap_values)
    else:
        if len(shap_values.shape) == 3:
            mean_abs_shap = np.abs(shap_values).mean(axis=0).mean(axis=1)
        else:
            mean_abs_shap = np.abs(shap_values).mean(axis=0)
            
    shap_df = pd.DataFrame({'Feature': feature_list, 'Importance': mean_abs_shap})
    shap_df = shap_df.sort_values('Importance', ascending=False)
    
    drop_count = int(len(feature_list) * 0.2)
    dropped = shap_df.tail(drop_count)['Feature'].tolist()
    print(f"Dropping bottom 20% features for {model_name}: {dropped}")
    
    final_features = shap_df.head(len(feature_list) - drop_count)['Feature'].tolist()
    
    print(f"Retraining final {model_name} XGBoost Model...")
    xgb_final = xgb.XGBClassifier(
        objective='multi:softprob', num_class=3, n_estimators=150,
        max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42
    )
    xgb_final.fit(X_train[final_features], y_train)
    
    xgb_final.save_model(f'models/usdkrw_{model_name.lower()}_xgboost.json')
    
    with open(f'models/{model_name.lower()}_features.txt', 'w') as f:
        for feat in final_features:
            f.write(feat + '\n')
            
    return xgb_final, final_features

def main():
    df = pd.read_csv('outputs/usdkrw_labeled.csv', index_col='Date', parse_dates=True)
    
    train_df = df.dropna(subset=['Primary_Target']).copy()
    train_df['Primary_Target'] = train_df['Primary_Target'].astype(int)
    y_all = train_df['Primary_Target']
    
    # --- 1. Global Model (M1980 Only) ---
    global_features = [
        'USDKRW_M1980_F24', 'USDKRW_M1980_F12', 'USDKRW_M1980_F6', 'USDKRW_M1980_VOL4_F6',
        'Spread_Term_M1980', 'Convexity_M1980', 'Vol_Adj_Spread_Term_M1980', 'Vol_Adj_Convexity_M1980',
        'VOL_Acceleration', 'HMM_Regime', 'HMM_Prob_Shock', 'M2000_Available'
    ]
    X_global = train_df[global_features].fillna(0)
    
    global_model, final_global_features = prune_and_train(X_global, y_all, global_features, "Global")
    
    # --- 2. Local Model (M1980 + M2000, 2008+) ---
    local_df = train_df[train_df.index >= '2008-01-01'].copy()
    y_local = local_df['Primary_Target']
    
    local_features = global_features + [
        'USDKRW_M2000_F24', 'USDKRW_M2000_F12', 'USDKRW_M2000_F6',
        'Spread_Term_M2000', 'Convexity_M2000', 'Spread_Consensus_F12'
    ]
    X_local = local_df[local_features].fillna(0)
    
    local_model, final_local_features = prune_and_train(X_local, y_local, local_features, "Local")
    
    print("Dual Ensemble Training Complete.")

if __name__ == '__main__':
    main()
