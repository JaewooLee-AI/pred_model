import pandas as pd
import numpy as np
import xgboost as xgb
import shap

def run_shap_pruning():
    print("Loading V9 Advanced Features for S&P 500...")
    df = pd.read_csv('../outputs/SP500_V9_Features.csv')
    target_col = 'Target_KAMA'
    
    # Base features
    base_m1980 = ['SP500_M1980_F6_Frac', 'SP500_M1980_F12_Frac', 'SP500_M1980_F24_Frac', 'SP500_M1980_VOL4_F6_Frac']
    base_m2000 = ['SP500_M2000_F6_Frac', 'SP500_M2000_F12_Frac', 'SP500_M2000_F24_Frac']
    
    spreads_a = ['Spread_A_F24_F6', 'Spread_A_F12_F6']
    spreads_b = ['Spread_B_F24_F6', 'Spread_B_F12_F6', 'Model_Spread_F6', 'Model_Spread_F12', 'Model_Spread_F24']
    
    tech_a = ['RSI_14', 'DMA_50']
    tech_b = ['BB_Width_20', 'Vol_Delta_4W']
    
    # Lag features
    lag_cols = [c for c in df.columns if ('_std_' in c or '_skew_' in c or '_roc_' in c)]
    hmm_col = ['HMM_Bull_Prob']
    
    track_a_features = base_m1980 + spreads_a + [c for c in lag_cols if 'M1980' in c] + hmm_col + tech_a
    track_b_features = track_a_features + base_m2000 + spreads_b + [c for c in lag_cols if 'M2000' in c] + tech_b
    
    print("\n--- Running SHAP for Track A (Macro Anchor) ---")
    df_a = df.dropna(subset=[target_col] + track_a_features).copy()
    X_a = df_a[track_a_features]
    y_a = df_a[target_col]
    
    spw_a = len(y_a[y_a == 0]) / len(y_a[y_a == 1]) if len(y_a[y_a == 1]) > 0 else 1.0
    print(f"Track A scale_pos_weight: {spw_a:.2f}")
    
    model_a = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, 
                               scale_pos_weight=spw_a, random_state=42)
    model_a.fit(X_a, y_a)
    
    explainer_a = shap.TreeExplainer(model_a)
    shap_values_a = explainer_a.shap_values(X_a)
    shap_sum_a = np.abs(shap_values_a).mean(axis=0)
    shap_df_a = pd.DataFrame({'Feature': track_a_features, 'SHAP_Value': shap_sum_a})
    shap_df_a = shap_df_a.sort_values('SHAP_Value', ascending=False)
    
    # Keep top 80% features
    keep_n_a = max(int(len(track_a_features) * 0.8), 3)
    pruned_a = shap_df_a.head(keep_n_a)['Feature'].tolist()
    
    with open('../outputs/SP500_V9_Pruned_Track_A.txt', 'w') as f:
        for feat in pruned_a:
            f.write(feat + '\n')
            
    print(f"Saved {keep_n_a} pruned Track A features out of {len(track_a_features)}.")

    print("\n--- Running SHAP for Track B (Micro Dynamics) ---")
    df_b = df.dropna(subset=[target_col] + track_b_features).copy()
    X_b = df_b[track_b_features]
    y_b = df_b[target_col]
    
    spw_b = len(y_b[y_b == 0]) / len(y_b[y_b == 1]) if len(y_b[y_b == 1]) > 0 else 1.0
    print(f"Track B scale_pos_weight: {spw_b:.2f}")
    
    model_b = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, 
                               scale_pos_weight=spw_b, random_state=42)
    model_b.fit(X_b, y_b)
    
    explainer_b = shap.TreeExplainer(model_b)
    shap_values_b = explainer_b.shap_values(X_b)
    shap_sum_b = np.abs(shap_values_b).mean(axis=0)
    shap_df_b = pd.DataFrame({'Feature': track_b_features, 'SHAP_Value': shap_sum_b})
    shap_df_b = shap_df_b.sort_values('SHAP_Value', ascending=False)
    
    keep_n_b = max(int(len(track_b_features) * 0.8), 3)
    pruned_b = shap_df_b.head(keep_n_b)['Feature'].tolist()
    
    with open('../outputs/SP500_V9_Pruned_Track_B.txt', 'w') as f:
        for feat in pruned_b:
            f.write(feat + '\n')
            
    print(f"Saved {keep_n_b} pruned Track B features out of {len(track_b_features)}.")

if __name__ == '__main__':
    run_shap_pruning()
