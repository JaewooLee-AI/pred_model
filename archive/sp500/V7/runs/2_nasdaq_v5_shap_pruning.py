import pandas as pd
import numpy as np
import xgboost as xgb
import shap

def run_shap_pruning():
    print("Loading V5-NDQ Features for NASDAQ...")
    df = pd.read_csv('../outputs/NASDAQ_V5_Features.csv')
    target_col = 'Target_KAMA'
    
    # Track A includes 10YUSB because Treasury Yield is a core macro anchor
    track_a_features = [
        'NASDAQ_M1980_F6_Frac', 'NASDAQ_M1980_F12_Frac', 'NASDAQ_M1980_F24_Frac',
        'NASDAQ_M1980_VOL4_F6_Frac', 'Spread_A_F24_F6', 'Spread_A_F12_F6',
        '10YUSB_Close_Frac'
    ]
    
    track_b_features = track_a_features + [
        'NASDAQ_M2000_F6_Frac', 'NASDAQ_M2000_F12_Frac', 'NASDAQ_M2000_F24_Frac',
        'Spread_B_F24_F6', 'Spread_B_F12_F6',
        'Model_Spread_F6', 'Model_Spread_F12', 'Model_Spread_F24'
    ]
    
    print("\n--- Running SHAP for Track A (Macro Anchor) ---")
    df_a = df.dropna(subset=[target_col] + track_a_features).copy()
    X_a = df_a[track_a_features]
    y_a = df_a[target_col]
    
    model_a = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    model_a.fit(X_a, y_a)
    
    explainer_a = shap.TreeExplainer(model_a)
    shap_values_a = explainer_a.shap_values(X_a)
    shap_sum_a = np.abs(shap_values_a).mean(axis=0)
    shap_df_a = pd.DataFrame({'Feature': track_a_features, 'SHAP_Value': shap_sum_a})
    shap_df_a = shap_df_a.sort_values('SHAP_Value', ascending=False)
    
    keep_n_a = max(int(len(track_a_features) * 0.8), 3)
    pruned_a = shap_df_a.head(keep_n_a)['Feature'].tolist()
    
    with open('../outputs/NASDAQ_V5_Pruned_Track_A.txt', 'w') as f:
        for feat in pruned_a:
            f.write(feat + '\n')

    print("\n--- Running SHAP for Track B (Micro Dynamics) ---")
    df_b = df.dropna(subset=[target_col] + track_b_features).copy()
    X_b = df_b[track_b_features]
    y_b = df_b[target_col]
    
    model_b = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    model_b.fit(X_b, y_b)
    
    explainer_b = shap.TreeExplainer(model_b)
    shap_values_b = explainer_b.shap_values(X_b)
    shap_sum_b = np.abs(shap_values_b).mean(axis=0)
    shap_df_b = pd.DataFrame({'Feature': track_b_features, 'SHAP_Value': shap_sum_b})
    shap_df_b = shap_df_b.sort_values('SHAP_Value', ascending=False)
    
    keep_n_b = max(int(len(track_b_features) * 0.8), 3)
    pruned_b = shap_df_b.head(keep_n_b)['Feature'].tolist()
    
    with open('../outputs/NASDAQ_V5_Pruned_Track_B.txt', 'w') as f:
        for feat in pruned_b:
            f.write(feat + '\n')
            
    print("Pruned Track A:", pruned_a)
    print("Pruned Track B:", pruned_b)

if __name__ == '__main__':
    run_shap_pruning()
