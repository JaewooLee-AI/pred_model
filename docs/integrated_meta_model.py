import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import TimeSeriesSplit

def load_and_merge_data():
    df_1980 = pd.read_csv('SP500_M1980_Expanded.csv', index_col=0, parse_dates=True)
    df_2000 = pd.read_csv('SP500_M2000_Expanded.csv', index_col=0, parse_dates=True)
    
    df_1980 = df_1980.rename(columns={'F6': 'M1980_F6', 'F12': 'M1980_F12', 'F18': 'M1980_F18', 'F24': 'M1980_F24'})
    df_2000 = df_2000.rename(columns={'F6': 'M2000_F6', 'F12': 'M2000_F12', 'F18': 'M2000_F18', 'F24': 'M2000_F24'})
    
    cols_to_use = ['M2000_F6', 'M2000_F12', 'M2000_F18', 'M2000_F24']
    df_merged = df_1980.join(df_2000[cols_to_use], how='inner')
    
    df_train = df_merged.dropna(subset=['Close']).copy()
    df_future = df_merged[df_merged['Close'].isna()].copy()
    
    return df_train, df_future

def apply_feature_engineering(df):
    base_features = [
        'M1980_F6', 'M1980_F12', 'M1980_F18', 'M1980_F24',
        'M2000_F6', 'M2000_F12', 'M2000_F18', 'M2000_F24'
    ]
    
    # 1. Spread (F12 - F24)
    df['M1980_Spread'] = df['M1980_F12'] - df['M1980_F24']
    df['M2000_Spread'] = df['M2000_F12'] - df['M2000_F24']
    
    # 2. Spread Momentum (Widening vs Narrowing)
    df['M1980_Spread_Mom'] = df['M1980_Spread'].diff().fillna(0)
    df['M2000_Spread_Mom'] = df['M2000_Spread'].diff().fillna(0)
    
    # 3. Co-Movement (Both Rising / Both Falling)
    # Using 4-week momentum of the base features
    df['M1980_F12_Change'] = df['M1980_F12'].diff(4).fillna(0)
    df['M1980_F24_Change'] = df['M1980_F24'].diff(4).fillna(0)
    df['M1980_Both_Up'] = ((df['M1980_F12_Change'] > 0) & (df['M1980_F24_Change'] > 0)).astype(int)
    df['M1980_Both_Down'] = ((df['M1980_F12_Change'] < 0) & (df['M1980_F24_Change'] < 0)).astype(int)
    
    df['M2000_F12_Change'] = df['M2000_F12'].diff(4).fillna(0)
    df['M2000_F24_Change'] = df['M2000_F24'].diff(4).fillna(0)
    df['M2000_Both_Up'] = ((df['M2000_F12_Change'] > 0) & (df['M2000_F24_Change'] > 0)).astype(int)
    df['M2000_Both_Down'] = ((df['M2000_F12_Change'] < 0) & (df['M2000_F24_Change'] < 0)).astype(int)
    
    engineered_features = base_features + [
        'M1980_Spread', 'M2000_Spread', 'M1980_Spread_Mom', 'M2000_Spread_Mom',
        'M1980_Both_Up', 'M1980_Both_Down', 'M2000_Both_Up', 'M2000_Both_Down'
    ]
    
    return df, engineered_features

def find_best_target_and_train(df, features):
    best_auc = 0
    best_horizon = 1
    best_model = None
    
    horizons = [1, 4, 8, 12]
    print("\n--- Evaluating Target Horizons (To Solve Early Exit) ---")
    
    for h in horizons:
        # Target: Will the price be higher `h` weeks from now?
        df[f'Target_{h}'] = (df['Close'].shift(-h) > df['Close']).astype(int)
        
        # Drop NaN targets for evaluation
        df_eval = df.dropna(subset=[f'Target_{h}'])
        X = df_eval[features].values
        y = df_eval[f'Target_{h}'].values
        
        tscv = TimeSeriesSplit(n_splits=5)
        auc_scores = []
        
        for train_index, test_index in tscv.split(X):
            X_train, X_test = X[train_index], X[test_index]
            y_train, y_test = y[train_index], y[test_index]
            
            model = HistGradientBoostingClassifier(
                learning_rate=0.05,
                max_depth=5,
                l2_regularization=0.1,
                max_iter=100,
                random_state=42
            )
            
            model.fit(X_train, y_train)
            if len(np.unique(y_test)) > 1:
                y_pred_proba = model.predict_proba(X_test)[:, 1]
                auc = roc_auc_score(y_test, y_pred_proba)
                auc_scores.append(auc)
        
        avg_auc = np.mean(auc_scores) if auc_scores else 0
        print(f"Horizon {h} weeks -> Validation ROC-AUC: {avg_auc:.4f}")
        
        if avg_auc > best_auc:
            best_auc = avg_auc
            best_horizon = h
            
    print(f"\n>> Best Horizon Selected: {best_horizon} weeks (ROC-AUC: {best_auc:.4f})")
    
    # Train final model on best horizon
    df['Target_Best'] = (df['Close'].shift(-best_horizon) > df['Close']).astype(int)
    df_final = df.dropna(subset=['Target_Best'])
    X_final = df_final[features].values
    y_final = df_final['Target_Best'].values
    
    final_model = HistGradientBoostingClassifier(
        learning_rate=0.05,
        max_depth=5,
        l2_regularization=0.1,
        max_iter=100,
        random_state=42
    )
    final_model.fit(X_final, y_final)
    
    return final_model, best_horizon

if __name__ == "__main__":
    print("Loading integrated data...")
    df_train, df_future = load_and_merge_data()
    df_train, features = apply_feature_engineering(df_train)
    
    print(f"Training data shape: {df_train.shape}")
    final_model, best_horizon = find_best_target_and_train(df_train, features)
    
    if not df_future.empty:
        print("\nGenerating Future Predictions...")
        df_future, _ = apply_feature_engineering(df_future)
        X_future = df_future[features].values
        future_preds = final_model.predict_proba(X_future)[:, 1]
        
        df_future['Trend_Prob_Up'] = future_preds
        df_future['Signal'] = (future_preds > 0.5).astype(int)
        
        print(df_future[['M1980_F12', 'M1980_F24', 'M1980_Spread', 'M1980_Both_Up', 'Trend_Prob_Up', 'Signal']].tail(10))
        
        df_future.to_csv('SP500_Integrated_Forecast.csv')
        print(f"\nSaved future forecasts (predicting {best_horizon}-week trend) to SP500_Integrated_Forecast.csv")
