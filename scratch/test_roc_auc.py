import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier
from sklearn.metrics import roc_curve, auc

def test_roc_auc():
    input_file = 'output/SP500.csv'
    if not os.path.exists(input_file):
        print(f"Error: {input_file} not found.")
        return
        
    df = pd.read_csv(input_file, index_col=0, parse_dates=True)
    
    # Base Features (Trend Scores)
    base_features = [
        'SP500_M1980_F6', 'SP500_M1980_F12', 'SP500_M1980_F24',
        'SP500_M2000_F6', 'SP500_M2000_F12', 'SP500_M2000_F24'
    ]
    
    # New Volatility Features
    vol_features = [
        'SP500_VOL4_M1980_F6', 'SP500_VOL4_M2000_F6'
    ]
    
    # Check if all columns exist
    missing_cols = [c for c in base_features + vol_features if c not in df.columns]
    if missing_cols:
        print(f"Error: Missing columns {missing_cols}")
        return
        
    # Drop rows with NaN in features
    df_clean = df.dropna(subset=base_features + vol_features + ['SP500_Close']).copy()
    
    # Define Target: F6 (6 weeks ahead) Return > 0 -> Class 1 (Up), else 0 (Down)
    df_clean['Target_Return'] = df_clean['SP500_Close'].shift(-6) / df_clean['SP500_Close'] - 1.0
    
    # Drop the tail where target is NaN (Future)
    df_eval = df_clean.dropna(subset=['Target_Return']).copy()
    
    df_eval['Target'] = (df_eval['Target_Return'] > 0).astype(int)
    
    # Time-series Split: Use recent 30% as Test set
    # Note: We must not shuffle to maintain time series integrity
    split_idx = int(len(df_eval) * 0.7)
    
    train_df = df_eval.iloc[:split_idx]
    test_df = df_eval.iloc[split_idx:]
    
    y_train = train_df['Target']
    y_test = test_df['Target']
    
    print(f"Train samples: {len(train_df)}, Test samples: {len(test_df)}")
    print(f"Test Set Up/Down Ratio: {y_test.mean():.2f}")
    
    # ---------------------------------------------------------
    # MODEL 1: BASE (Trend Only)
    # ---------------------------------------------------------
    X_train_base = train_df[base_features]
    X_test_base = test_df[base_features]
    
    model_base = XGBClassifier(eval_metric='logloss', random_state=42)
    model_base.fit(X_train_base, y_train)
    
    y_pred_base_prob = model_base.predict_proba(X_test_base)[:, 1]
    fpr_base, tpr_base, _ = roc_curve(y_test, y_pred_base_prob)
    auc_base = auc(fpr_base, tpr_base)
    
    # ---------------------------------------------------------
    # MODEL 2: NEW (Trend + Volatility)
    # ---------------------------------------------------------
    X_train_new = train_df[base_features + vol_features]
    X_test_new = test_df[base_features + vol_features]
    
    model_new = XGBClassifier(eval_metric='logloss', random_state=42)
    model_new.fit(X_train_new, y_train)
    
    y_pred_new_prob = model_new.predict_proba(X_test_new)[:, 1]
    fpr_new, tpr_new, _ = roc_curve(y_test, y_pred_new_prob)
    auc_new = auc(fpr_new, tpr_new)
    
    print(f"\n--- ROC-AUC Results ---")
    print(f"Base Model (Trend Only) AUC : {auc_base:.4f}")
    print(f"New Model (+Volatility) AUC : {auc_new:.4f}")
    print(f"Improvement: {(auc_new - auc_base):.4f}")
    
    # ---------------------------------------------------------
    # PLOTTING
    # ---------------------------------------------------------
    plt.style.use('dark_background')
    plt.figure(figsize=(10, 8))
    
    plt.plot(fpr_base, tpr_base, color='cyan', lw=2, linestyle='--', label=f'Base Model (AUC = {auc_base:.3f})')
    plt.plot(fpr_new, tpr_new, color='lime', lw=3, label=f'New Model w/ VOL_4 (AUC = {auc_new:.3f})')
    plt.plot([0, 1], [0, 1], color='white', lw=1, linestyle=':', alpha=0.5) # Diagonal
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', color='white', fontsize=12)
    plt.ylabel('True Positive Rate', color='white', fontsize=12)
    plt.title('ROC-AUC Comparison: Adding VOL_4 F6 Target', color='white', fontsize=16)
    plt.legend(loc="lower right", fontsize=12)
    plt.grid(True, alpha=0.2)
    
    output_path = '/Users/jwlee/.gemini/antigravity/brain/e120be77-1003-4327-9f9e-994bed6d2f3b/ROC_AUC_Comparison_VOL4.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"\nSuccessfully generated: {output_path}")
    
    # Feature Importance for New Model
    importance = model_new.feature_importances_
    features = base_features + vol_features
    fi_df = pd.DataFrame({'Feature': features, 'Importance': importance}).sort_values(by='Importance', ascending=False)
    print("\n--- Feature Importance (New Model) ---")
    print(fi_df)

if __name__ == '__main__':
    test_roc_auc()
