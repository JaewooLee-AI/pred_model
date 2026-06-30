import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import warnings
warnings.filterwarnings('ignore')

def main():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    old_path = os.path.join(base_dir, 'data', 'rebuilt', 'SP500_M1980.csv')
    new_path = os.path.join(base_dir, 'data', 'rebuilt', 'SP500.csv')

    print("==================================================")
    print("      SP500 OLD VS NEW DATASET COMPARISON")
    print("==================================================")

    # 1. Load datasets
    if not os.path.exists(old_path):
        print(f"[ERROR] Old dataset not found: {old_path}")
        return
    if not os.path.exists(new_path):
        print(f"[ERROR] New dataset not found: {new_path}")
        return

    df_old = pd.read_csv(old_path, index_col='Date', parse_dates=True).sort_index()
    df_new = pd.read_csv(new_path, index_col='Date', parse_dates=True).sort_index()

    # Identify shared dates
    common_dates = df_old.index.intersection(df_new.index)
    print(f"Old dataset shape: {df_old.shape} | Dates: {df_old.index.min().strftime('%Y-%m-%d')} to {df_old.index.max().strftime('%Y-%m-%d')}")
    print(f"New dataset shape: {df_new.shape} | Dates: {df_new.index.min().strftime('%Y-%m-%d')} to {df_new.index.max().strftime('%Y-%m-%d')}")
    print(f"Common dates: {len(common_dates)} weeks\n")

    df_old = df_old.loc[common_dates]
    df_new = df_new.loc[common_dates]

    # Columns of interest
    cols = ['SP500_M1980_F12', 'SP500_M1980_F24']

    # 2. Direct Feature Comparison (Correlation, MAE, Max Diff)
    print("--- 1. Direct Feature Similarity Metrics ---")
    for col in cols:
        val_old = df_old[col]
        val_new = df_new[col]

        # Sync non-null mask
        valid_mask = val_old.notna() & val_new.notna()
        v_old = val_old[valid_mask]
        v_new = val_new[valid_mask]

        if len(v_old) == 0:
            print(f"[{col}] No overlapping non-null data to compare.")
            continue

        corr = v_old.corr(v_new)
        mae = (v_old - v_new).abs().mean()
        max_diff = (v_old - v_new).abs().max()
        exact_match = (v_old == v_new).sum()
        pct_match = (exact_match / len(v_old)) * 100

        print(f"[{col}] Valid rows: {len(v_old)}")
        print(f"  -> Pearson Correlation: {corr:.4f}")
        print(f"  -> Mean Absolute Error (MAE): {mae:.4f}")
        print(f"  -> Max Absolute Difference: {max_diff:.4f}")
        print(f"  -> Exact Match Count: {exact_match}/{len(v_old)} ({pct_match:.2f}%)\n")

    # 3. Build features & target for Model Training
    # Target: Close price direction 12 weeks ahead
    target_horizon = 12
    
    # We use df_new['SP500_Close'] as the ground-truth close price since it's updated
    close_prices = df_new['SP500_Close']
    target_series = (close_prices.shift(-target_horizon) > close_prices).astype(float)
    # Mark NaNs where future prices are unknown
    target_series[close_prices.shift(-target_horizon).isna()] = np.nan

    # Align target back to dataframes
    df_old['Target'] = target_series
    df_new['Target'] = target_series

    # Feature engineering (Spreads)
    df_old['Spread_M1980_F24_F12'] = df_old['SP500_M1980_F24'] - df_old['SP500_M1980_F12']
    df_new['Spread_M1980_F24_F12'] = df_new['SP500_M1980_F24'] - df_new['SP500_M1980_F12']

    features = ['SP500_M1980_F12', 'SP500_M1980_F24', 'Spread_M1980_F24_F12']

    # Define training and testing periods
    # We train on historical data up to 2023-12-31
    # We test on 2024-01-01 to 2025-02-28 (which is the non-null test period)
    train_start = '2010-01-01'
    train_end = '2023-12-31'
    test_start = '2024-01-01'
    test_end = '2025-02-28'

    print("--- 2. Model Training & Evaluation (2024-2025) ---")
    print(f"Train Period: {train_start} to {train_end}")
    print(f"Test Period : {test_start} to {test_end}\n")

    def run_eval(df, name):
        # Filter train/test masks
        train_mask = (df.index >= train_start) & (df.index <= train_end) & df['Target'].notna() & df[features].notna().all(axis=1)
        test_mask = (df.index >= test_start) & (df.index <= test_end) & df['Target'].notna() & df[features].notna().all(axis=1)

        X_train = df.loc[train_mask, features]
        y_train = df.loc[train_mask, 'Target']

        X_test = df.loc[test_mask, features]
        y_test = df.loc[test_mask, 'Target']

        print(f"[{name}] Train samples: {len(X_train)} | Test samples: {len(X_test)}")

        if len(X_train) == 0 or len(X_test) == 0:
            print(f"[{name}] Insufficient samples for evaluation.")
            return None

        # Train XGBoost Classifier
        model = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.05,
            random_state=42,
            n_jobs=-1
        )
        model.fit(X_train, y_train)

        # Predict
        y_pred = model.predict(X_test)

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        metrics = {
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1
        }
        return metrics

    # Run for both datasets
    metrics_old = run_eval(df_old, "Old (SP500_M1980.csv)")
    metrics_new = run_eval(df_new, "New (SP500.csv)")

    if metrics_old and metrics_new:
        print("\n--- 3. Performance Metrics Comparison ---")
        comparison = pd.DataFrame({
            'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score'],
            'Old Dataset': [metrics_old['Accuracy'], metrics_old['Precision'], metrics_old['Recall'], metrics_old['F1-Score']],
            'New Dataset': [metrics_new['Accuracy'], metrics_new['Precision'], metrics_new['Recall'], metrics_new['F1-Score']],
        })
        comparison['Difference (New - Old)'] = comparison['New Dataset'] - comparison['Old Dataset']
        
        # Format percentages
        for col in ['Old Dataset', 'New Dataset', 'Difference (New - Old)']:
            comparison[col] = comparison[col].map(lambda x: f"{x*100:.2f}%")
            
        print(comparison.to_string(index=False))
        print("==================================================")

if __name__ == '__main__':
    main()
