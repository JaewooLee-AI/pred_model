import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

def get_top_mi_features(X, y, k=15):
    class_counts = y.value_counts()
    if len(class_counts) < 2 or class_counts.min() < 4:
        return X.columns[:k].tolist()
    mi_scores = mutual_info_classif(X, y, random_state=42)
    mi_series = pd.Series(mi_scores, index=X.columns).sort_values(ascending=False)
    return mi_series.head(k).index.tolist()

def walk_forward_train_predict(df, feature_cols, start_year, name, top_k):
    print(f"--- Training {name} (from {start_year}) with Walk-Forward MI ---")
    
    df_valid = df[df['Date'].dt.year >= start_year].copy()
    pred_probs = []
    
    years = sorted(df_valid[df_valid['Date'].dt.year <= 2025]['Date'].dt.year.unique())
    
    for target_year in years:
        train_mask = (df['Date'].dt.year >= start_year) & (df['Date'].dt.year < target_year)
        test_mask = (df['Date'].dt.year == target_year)
        
        if not train_mask.any():
            train_mask = test_mask
            
        X_train_full = df.loc[train_mask, feature_cols].fillna(0)
        y_train = df.loc[train_mask, 'Target_Signal'].astype(int)
        
        sel_feats = get_top_mi_features(X_train_full, y_train, k=top_k)
        X_train = X_train_full[sel_feats]
        
        xgb_cls = xgb.XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            objective='multi:softprob',
            num_class=3,
            random_state=42
        )
        
        # Add dummy rows for missing classes to satisfy XGBoost strict check
        unique_classes = np.unique(y_train)
        if len(unique_classes) < 3:
            missing_classes = list(set([0, 1, 2]) - set(unique_classes))
            dummy_X = pd.DataFrame([X_train.mean().to_dict()] * len(missing_classes))
            dummy_y = pd.Series(missing_classes)
            X_train = pd.concat([X_train, dummy_X], ignore_index=True)
            y_train = pd.concat([y_train, dummy_y], ignore_index=True)

        if len(np.unique(y_train)) > 1:
            xgb_cls.fit(X_train, y_train)
            X_test = df.loc[test_mask, sel_feats].fillna(0)
            probs = xgb_cls.predict_proba(X_test)
        else:
            probs = np.zeros((test_mask.sum(), 3))
            probs[:, int(y_train.iloc[0])] = 1.0
            
        pred_probs.append(probs)
        
    # Future
    train_mask = (df['Date'].dt.year >= start_year) & (df['Date'].dt.year <= 2025)
    test_mask = (df['Date'].dt.year >= 2026)
    
    X_train_full = df.loc[train_mask, feature_cols].fillna(0)
    y_train = df.loc[train_mask, 'Target_Signal'].astype(int)
    sel_feats = get_top_mi_features(X_train_full, y_train, k=top_k)
    X_train = X_train_full[sel_feats]
    
    xgb_cls = xgb.XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, 
                                objective='multi:softprob', num_class=3, random_state=42)
    
    unique_classes = np.unique(y_train)
    if len(unique_classes) < 3:
        missing_classes = list(set([0, 1, 2]) - set(unique_classes))
        dummy_X = pd.DataFrame([X_train.mean().to_dict()] * len(missing_classes))
        dummy_y = pd.Series(missing_classes)
        X_train = pd.concat([X_train, dummy_X], ignore_index=True)
        y_train = pd.concat([y_train, dummy_y], ignore_index=True)

    xgb_cls.fit(X_train, y_train)
    
    X_test = df.loc[test_mask, sel_feats].fillna(0)
    future_probs = xgb_cls.predict_proba(X_test)
    pred_probs.append(future_probs)
    
    all_probs = np.vstack(pred_probs)
    
    res_df = df_valid[['Date', 'Target_Signal', 'Liquidity_Regime']].copy()
    res_df[f'{name}_Prob_DOWN'] = all_probs[:, 0]
    res_df[f'{name}_Prob_SIDE'] = all_probs[:, 1]
    res_df[f'{name}_Prob_UP'] = all_probs[:, 2]
    
    return res_df

def main():
    print("10YUSB V2 Dual-Pipeline Hybrid Learning...")
    try:
        df = pd.read_csv('outputs/10YUSB_Labeled.csv')
    except Exception as e:
        print(f"Error loading labeled data: {e}")
        return

    df['Date'] = pd.to_datetime(df['Date'])
    
    m1980_cols = [c for c in df.columns if 'M1980' in c and c not in ['Date', '10YUSB_Close']]
    adv_cols = ['Is_M2000_Missing', 'Term_Spread', 'Vol_Adjusted_Momentum', 'Liquidity_Regime']
    adv_cols = [c for c in adv_cols if c in df.columns]
    m2000_cols = [c for c in df.columns if 'M2000' in c and c not in ['Date', '10YUSB_Close']]
    
    features_model_A = list(set(m1980_cols + adv_cols))
    adv_cols_B = adv_cols + (['Model_Divergence'] if 'Model_Divergence' in df.columns else [])
    features_model_B = list(set(m1980_cols + m2000_cols + adv_cols_B))
    
    res_A = walk_forward_train_predict(df, features_model_A, 1995, "Model_A", 15)
    res_B = walk_forward_train_predict(df, features_model_B, 2008, "Model_B", 20)
    
    combined = pd.merge(res_A, res_B.drop(columns=['Target_Signal', 'Liquidity_Regime']), on='Date', how='left')
    
    print("--- Training Meta-Classifier for Soft Routing ---")
    train_meta = combined[(combined['Date'].dt.year >= 2008) & (combined['Date'].dt.year <= 2025)].copy()
    
    train_meta['Years_Since_2008'] = train_meta['Date'].dt.year - 2008
    
    pred_B_class = train_meta[['Model_B_Prob_DOWN', 'Model_B_Prob_SIDE', 'Model_B_Prob_UP']].values.argmax(axis=1)
    true_class = train_meta['Target_Signal'].values
    target_meta = (pred_B_class == true_class).astype(int)
    
    meta_X = train_meta[['Liquidity_Regime', 'Years_Since_2008']]
    meta_clf = LogisticRegression(random_state=42, class_weight='balanced')
    meta_clf.fit(meta_X, target_meta)
    
    all_meta_X = combined.loc[combined['Date'].dt.year >= 2008, ['Liquidity_Regime']].copy()
    all_meta_X['Years_Since_2008'] = combined.loc[combined['Date'].dt.year >= 2008, 'Date'].dt.year - 2008
    
    weight_B = meta_clf.predict_proba(all_meta_X)[:, 1]
    
    combined['Weight_B'] = 0.0
    combined.loc[combined['Date'].dt.year >= 2008, 'Weight_B'] = weight_B
    
    for cls in ['DOWN', 'SIDE', 'UP']:
        prob_A = combined[f'Model_A_Prob_{cls}'].fillna(0)
        prob_B = combined[f'Model_B_Prob_{cls}'].fillna(0)
        w_B = combined['Weight_B']
        w_A = 1.0 - w_B
        combined[f'Ensemble_Prob_{cls}'] = w_A * prob_A + w_B * prob_B
        
    combined.to_csv('outputs/10YUSB_Future_Predictions.csv', index=False)
    print("V2 Dual Pipeline Predictions Saved to outputs/10YUSB_Future_Predictions.csv")

if __name__ == "__main__":
    main()
