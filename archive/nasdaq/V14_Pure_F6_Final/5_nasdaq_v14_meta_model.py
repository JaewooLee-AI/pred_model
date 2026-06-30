import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier

def main():
    df = pd.read_csv('outputs/nasdaq_v14_primary_inferred.csv', index_col='Date', parse_dates=True)
    
    # We only train meta-model on periods where we know the ground truth
    train_df = df.dropna(subset=['Primary_Target']).copy()
    
    # Meta Target: 1 if Primary Model correctly predicted Bull (Target=1), else 0.
    # Wait, meta-labeling is typically: when primary says "bet", is it right?
    # Let's define Meta_Target = 1 if Primary_Target == 1 else 0
    # And we train it specifically to double-check the Bull signals.
    # Alternatively, target = (Primary_Signal == Primary_Target).astype(int)
    # Let's train it to predict if it's actually Bull (Target=1) 
    # to filter out false positives from Primary_Signal.
    
    train_df['Meta_Target'] = (train_df['Primary_Target'] == 1).astype(int)
    
    with open('models/final_features.txt', 'r') as f:
        primary_features = [line.strip() for line in f.readlines()]
        
    meta_features = primary_features + ['Primary_Prob_Bull', 'Primary_Prob_Bear', 'Primary_Prob_Side']
    
    X_train = train_df[meta_features].fillna(0)
    y_train = train_df['Meta_Target']
    
    print("Training Secondary Meta-Model (RandomForest)...")
    meta_model = RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42, class_weight='balanced')
    meta_model.fit(X_train, y_train)
    
    import joblib
    joblib.dump(meta_model, 'models/nasdaq_v14_meta_rf.pkl')
    
    # Predict for all rows
    X_all = df[meta_features].fillna(0)
    meta_probs = meta_model.predict_proba(X_all)[:, 1] # Prob that it's truly Bull
    
    df['Meta_Prob'] = meta_probs
    
    from sklearn.metrics import f1_score
    
    # --- Optimize Threshold ---
    best_threshold = 0.5
    best_f1 = -1
    
    eval_mask = df['Primary_Target'].notna()
    y_true = (df.loc[eval_mask, 'Primary_Target'] == 1).astype(int)
    prim_sig = df.loc[eval_mask, 'Primary_Signal']
    m_prob = df.loc[eval_mask, 'Meta_Prob']
    
    for t in np.arange(0.40, 0.91, 0.01):
        temp_signal = (prim_sig * (m_prob >= t)).astype(int)
        score = f1_score(y_true, temp_signal, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = t
            
    print(f"Optimized Meta Threshold: {best_threshold:.2f} (Historical F1 Score: {best_f1:.4f})")
    
    # Final Signal: Primary says Bull (1) AND Meta agrees with >= best_threshold confidence
    df['Final_Signal'] = (df['Primary_Signal'] * (df['Meta_Prob'] >= best_threshold)).astype(int)
    
    df.to_csv('outputs/nasdaq_v14_final_inference.csv')
    print("Meta-labeling and Final inference complete. Saved to outputs/nasdaq_v14_final_inference.csv")

if __name__ == '__main__':
    main()
