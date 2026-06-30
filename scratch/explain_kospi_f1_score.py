import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score
from sklearn.model_selection import TimeSeriesSplit

def main():
    # Load dataset
    df = pd.read_csv('KOSPI/V16_Strict_OOS/outputs/kospi_v16_final.csv', index_col='Date', parse_dates=True)
    
    # Filter only rows with valid Meta_Target
    train_mask = df['Meta_Target'].notna()
    train_df = df[train_mask]
    
    meta_features = [
        'KOSPI_M1980_F12', 'KOSPI_M1980_F24',
        'KOSPI_M2000_F12', 'KOSPI_M2000_F24',
        'Spread_M1980_F24_F12', 'Spread_M2000_F24_F12',
        'Spread_Consensus_F12', 'Spread_Consensus_F24',
        'Dist_KAMA'
    ]
    
    X = train_df[meta_features].values
    y = train_df['Meta_Target'].values.astype(int)
    probs = train_df['Meta_Probability'].values
    
    # Load threshold
    with open('KOSPI/V16_Strict_OOS/models/meta_threshold.txt', 'r') as f:
        threshold = float(f.readline().strip())
        
    print(f"Loaded threshold: {threshold:.4f}\n")
    
    # ------------------ 1. Full In-Sample Evaluation (Entire History) ------------------
    y_pred_is_all = (probs >= threshold).astype(int)
    f1_is_all = f1_score(y, y_pred_is_all, pos_label=1, zero_division=0)
    prec_is_all = precision_score(y, y_pred_is_all, pos_label=1, zero_division=0)
    rec_is_all = recall_score(y, y_pred_is_all, pos_label=1, zero_division=0)
    acc_is_all = accuracy_score(y, y_pred_is_all)
    
    print("=== [1] 전체 기간 인샘플 (In-Sample) 성능 ===")
    print(f"기간: {train_df.index.min().strftime('%Y-%m-%d')} ~ {train_df.index.max().strftime('%Y-%m-%d')} ({len(train_df)}주)")
    print(f"F1-Score: {f1_is_all*100:.2f}%")
    print(f"정밀도 (Win Rate): {prec_is_all*100:.2f}%")
    print(f"재현율 (Recall): {rec_is_all*100:.2f}%")
    print(f"정확도 (Accuracy): {acc_is_all*100:.2f}%")
    print()
    
    # ------------------ 2. In-Sample Evaluation (2024년 이후) ------------------
    df_2024 = train_df[train_df.index >= '2024-01-01']
    y_2024 = df_2024['Meta_Target'].values.astype(int)
    probs_2024 = df_2024['Meta_Probability'].values
    y_pred_is_2024 = (probs_2024 >= threshold).astype(int)
    
    f1_is_2024 = f1_score(y_2024, y_pred_is_2024, pos_label=1, zero_division=0)
    prec_is_2024 = precision_score(y_2024, y_pred_is_2024, pos_label=1, zero_division=0)
    rec_is_2024 = recall_score(y_2024, y_pred_is_2024, pos_label=1, zero_division=0)
    acc_is_2024 = accuracy_score(y_2024, y_pred_is_2024)
    
    print("=== [2] 2024년 이후 인샘플 (In-Sample) 성능 ===")
    print(f"기간: {df_2024.index.min().strftime('%Y-%m-%d')} ~ {df_2024.index.max().strftime('%Y-%m-%d')} ({len(df_2024)}주)")
    print(f"F1-Score: {f1_is_2024*100:.2f}%")
    print(f"정밀도 (Win Rate): {prec_is_2024*100:.2f}%")
    print(f"재현율 (Recall): {rec_is_2024*100:.2f}%")
    print(f"정확도 (Accuracy): {acc_is_2024*100:.2f}%")
    print()
    
    # ------------------ 3. Out-of-Sample Walk-Forward Simulation (TimeSeriesSplit) ------------------
    tscv = TimeSeriesSplit(n_splits=5)
    
    oos_probs = np.zeros(len(train_df))
    oos_preds = np.zeros(len(train_df))
    
    # Store results
    print("=== [3] 5-Fold 시계열 교차검증 (Out-of-Sample TimeSeries CV) ===")
    
    for fold, (train_idx, test_idx) in enumerate(tscv.split(X)):
        X_tr, y_tr = X[train_idx], y[train_idx]
        X_te, y_te = X[test_idx], y[test_idx]
        
        # Train fold model
        fold_model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            random_state=42,
            n_jobs=-1
        )
        fold_model.fit(X_tr, y_tr)
        
        # Predict on out-of-sample fold
        te_probs = fold_model.predict_proba(X_te)[:, 1]
        oos_probs[test_idx] = te_probs
        
    # We only evaluate on the test folds (indices from the splits)
    evaluated_mask = oos_probs > 0
    y_true_oos = y[evaluated_mask]
    probs_oos = oos_probs[evaluated_mask]
    
    # Optimize threshold on OOS predictions or use the fixed threshold
    y_pred_oos_fixed = (probs_oos >= threshold).astype(int)
    f1_oos_fixed = f1_score(y_true_oos, y_pred_oos_fixed, pos_label=1, zero_division=0)
    prec_oos_fixed = precision_score(y_true_oos, y_pred_oos_fixed, pos_label=1, zero_division=0)
    rec_oos_fixed = recall_score(y_true_oos, y_pred_oos_fixed, pos_label=1, zero_division=0)
    acc_oos_fixed = accuracy_score(y_true_oos, y_pred_oos_fixed)
    
    print(f"평가 대상 (OOS 검증 기간): {train_df.index[evaluated_mask].min().strftime('%Y-%m-%d')} ~ {train_df.index[evaluated_mask].max().strftime('%Y-%m-%d')} ({len(y_true_oos)}주)")
    print(f"OOS F1-Score (Threshold={threshold:.2f}): {f1_oos_fixed*100:.2f}%")
    print(f"OOS 정밀도 (Win Rate): {prec_oos_fixed*100:.2f}%")
    print(f"OOS 재현율 (Recall): {rec_oos_fixed*100:.2f}%")
    print(f"OOS 정확도 (Accuracy): {acc_oos_fixed*100:.2f}%")
    print()
    
    # ------------------ 4. OOS Evaluation for 2024년 이후 ------------------
    # Let's find which indices correspond to 2024-01-01 onwards in the evaluated OOS set
    df_evaluated = train_df[evaluated_mask]
    mask_2024_oos = df_evaluated.index >= '2024-01-01'
    
    y_true_oos_2024 = y_true_oos[mask_2024_oos]
    probs_oos_2024 = probs_oos[mask_2024_oos]
    y_pred_oos_2024 = (probs_oos_2024 >= threshold).astype(int)
    
    f1_oos_2024 = f1_score(y_true_oos_2024, y_pred_oos_2024, pos_label=1, zero_division=0)
    prec_oos_2024 = precision_score(y_true_oos_2024, y_pred_oos_2024, pos_label=1, zero_division=0)
    rec_oos_2024 = recall_score(y_true_oos_2024, y_pred_oos_2024, pos_label=1, zero_division=0)
    acc_oos_2024 = accuracy_score(y_true_oos_2024, y_pred_oos_2024)
    
    print("=== [4] 2024년 이후 아웃오브샘플 (Out-of-Sample) 성능 ===")
    print(f"기간: {df_evaluated[mask_2024_oos].index.min().strftime('%Y-%m-%d')} ~ {df_evaluated[mask_2024_oos].index.max().strftime('%Y-%m-%d')} ({len(y_true_oos_2024)}주)")
    print(f"OOS F1-Score: {f1_oos_2024*100:.2f}%")
    print(f"OOS 정밀도 (Win Rate): {prec_oos_2024*100:.2f}%")
    print(f"OOS 재현율 (Recall): {rec_oos_2024*100:.2f}%")
    print(f"OOS 정확도 (Accuracy): {acc_oos_2024*100:.2f}%")
    print()

if __name__ == '__main__':
    main()
