import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import mutual_info_classif
import warnings
warnings.filterwarnings('ignore')

def get_top_mi_features(X, y, k=10):
    if len(np.unique(y)) <= 1 or len(X) < 10:
        return list(X.columns[:k])
    
    mi = mutual_info_classif(X, y, random_state=42)
    mi_series = pd.Series(mi, index=X.columns)
    return list(mi_series.nlargest(k).index)

def walk_forward_train_predict(df, start_year, feature_cols, top_k=15):
    predictions = []
    
    years = sorted(df[df['Date'].dt.year >= start_year]['Date'].dt.year.unique())
    target_years = [y for y in years if y <= 2025]
    
    # Historical Walk-Forward (till 2025)
    for target_year in target_years:
        train_mask = (df['Date'].dt.year >= start_year) & (df['Date'].dt.year < target_year)
        test_mask = (df['Date'].dt.year == target_year)
        
        if train_mask.sum() < 50:
            train_mask = test_mask
            
        X_train_full = df.loc[train_mask, feature_cols].fillna(0)
        y_train = df.loc[train_mask, 'Target_Signal'].astype(int)
        
        sel_feats = get_top_mi_features(X_train_full, y_train, k=top_k)
        X_train = X_train_full[sel_feats]
        
        # Add dummy rows to ensure all classes [0, 1, 2] are present in training
        unique_classes = np.unique(y_train)
        missing_classes = set([0, 1, 2]) - set(unique_classes)
        if missing_classes:
            for mc in missing_classes:
                dummy_row = X_train.iloc[0:1].copy()
                X_train = pd.concat([X_train, dummy_row], ignore_index=True)
                y_train = pd.concat([y_train, pd.Series([mc])], ignore_index=True)
                
        X_test = df.loc[test_mask, sel_feats].fillna(0)
        
        model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, 
                                  objective='multi:softprob', num_class=3, random_state=42)
        model.fit(X_train, y_train)
        
        probs = model.predict_proba(X_test)
        
        res = pd.DataFrame(probs, columns=['Prob_DOWN', 'Prob_SIDEWAYS', 'Prob_UP'], index=df[test_mask].index)
        predictions.append(res)
        
    # Future Prediction (2026+) - Pure Inference
    train_mask = (df['Date'].dt.year >= start_year) & (df['Date'].dt.year <= 2025)
    test_mask = (df['Date'].dt.year >= 2026)
    
    X_train_full = df.loc[train_mask, feature_cols].fillna(0)
    y_train = df.loc[train_mask, 'Target_Signal'].astype(int)
    sel_feats = get_top_mi_features(X_train_full, y_train, k=top_k)
    X_train = X_train_full[sel_feats]
    
    unique_classes = np.unique(y_train)
    missing_classes = set([0, 1, 2]) - set(unique_classes)
    if missing_classes:
        for mc in missing_classes:
            dummy_row = X_train.iloc[0:1].copy()
            X_train = pd.concat([X_train, dummy_row], ignore_index=True)
            y_train = pd.concat([y_train, pd.Series([mc])], ignore_index=True)
            
    model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, 
                              objective='multi:softprob', num_class=3, random_state=42)
    model.fit(X_train, y_train)
    
    X_test = df.loc[test_mask, sel_feats].fillna(0)
    if len(X_test) > 0:
        probs = model.predict_proba(X_test)
        res = pd.DataFrame(probs, columns=['Prob_DOWN', 'Prob_SIDEWAYS', 'Prob_UP'], index=df[test_mask].index)
        predictions.append(res)
        
    return pd.concat(predictions).sort_index()

def run_hybrid_pipeline():
    print("DX Dual-Pipeline Hybrid Learning...")
    try:
        df = pd.read_csv('outputs/DX_Labeled.csv')
    except Exception as e:
        print(f"Error loading labeled data: {e}")
        return

    df['Date'] = pd.to_datetime(df['Date'])
    
    # Base Model (Model A): M1980 features only, from 1995
    print("--- Training Model_A (from 1995) with Walk-Forward MI ---")
    feat_A = [c for c in df.columns if 'M1980' in c and c != 'Date'] + ['Term_Spread']
    preds_A = walk_forward_train_predict(df, 1995, feat_A)
    preds_A.columns = [f"{c}_A" for c in preds_A.columns]
    
    # Augmented Model (Model B): M1980 + M2000 features, from 2008
    print("--- Training Model_B (from 2008) with Walk-Forward MI ---")
    feat_B = [c for c in df.columns if ('M1980' in c or 'M2000' in c) and c not in ['Date', 'Is_M2000_Missing']] 
    feat_B += ['Term_Spread', 'MidLong_Spread', 'Model_Divergence', 'Vol_Adjusted_Momentum']
    preds_B = walk_forward_train_predict(df, 2008, feat_B)
    preds_B.columns = [f"{c}_B" for c in preds_B.columns]
    
    df_res = df[['Date', 'DX_Close', 'Liquidity_Regime', 'Target_Signal']].copy()
    df_res = df_res.join(preds_A).join(preds_B)
    
    # Fill NaN for Model B pre-2008 with Model A's predictions (fallback)
    for c in ['Prob_DOWN', 'Prob_SIDEWAYS', 'Prob_UP']:
        df_res[f"{c}_B"] = df_res[f"{c}_B"].fillna(df_res[f"{c}_A"])
        
    # Meta Classifier Training (2008 to 2025)
    print("--- Training Meta-Classifier for Soft Routing ---")
    meta_mask = (df_res['Date'].dt.year >= 2008) & (df_res['Date'].dt.year <= 2025)
    train_meta = df_res[meta_mask].copy()
    
    # Target: Did Model B predict correctly?
    pred_class_B = train_meta[['Prob_DOWN_B', 'Prob_SIDEWAYS_B', 'Prob_UP_B']].values.argmax(axis=1)
    true_class = train_meta['Target_Signal'].values
    train_meta['B_Correct'] = (pred_class_B == true_class).astype(int)
    
    # Features for Meta-Learner: Time and Liquidity Regime
    train_meta['Years_Since_2008'] = train_meta['Date'].dt.year - 2008
    X_meta = train_meta[['Liquidity_Regime', 'Years_Since_2008']].fillna(0)
    y_meta = train_meta['B_Correct']
    
    meta_model = LogisticRegression(class_weight='balanced')
    meta_model.fit(X_meta, y_meta)
    
    # Apply Meta-Classifier to entire dataset to get dynamic weights
    df_res['Years_Since_2008'] = np.maximum(df_res['Date'].dt.year - 2008, 0)
    X_meta_all = df_res[['Liquidity_Regime', 'Years_Since_2008']].fillna(0)
    weight_B = meta_model.predict_proba(X_meta_all)[:, 1]
    
    df_res['Weight_B'] = weight_B
    df_res['Weight_A'] = 1.0 - weight_B
    
    # Final Blended Probabilities
    for c in ['DOWN', 'SIDEWAYS', 'UP']:
        df_res[f'Final_Prob_{c}'] = df_res[f'Prob_{c}_A'] * df_res['Weight_A'] + df_res[f'Prob_{c}_B'] * df_res['Weight_B']
        
    output_path = 'outputs/DX_Future_Predictions.csv'
    df_res.to_csv(output_path, index=False)
    print(f"Dual Pipeline Predictions Saved to {output_path}")

if __name__ == "__main__":
    run_hybrid_pipeline()
