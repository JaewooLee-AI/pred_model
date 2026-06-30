import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

def run_meta_toggling():
    print("V8 Meta Toggling (Logistic Ensemble)...")
    df = pd.read_csv('../outputs/SP500_V8_Advanced_Models.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Calculate Vol_Z_Score
    df['Vol_Expanding_Mean'] = df['SP500_M1980_VOL4_F6_Frac'].expanding().mean()
    df['Vol_Expanding_Std'] = df['SP500_M1980_VOL4_F6_Frac'].expanding().std()
    df['Vol_Z_Score'] = (df['SP500_M1980_VOL4_F6_Frac'] - df['Vol_Expanding_Mean']) / df['Vol_Expanding_Std'].replace(0, 1)
    
    # Fallback missing Prob_B to Prob_A
    df['Prob_B'] = df['Prob_B'].fillna(df['Prob_A'])
    
    meta_features = ['Prob_A', 'Prob_B', 'HMM_Bull_Prob', 'Vol_Z_Score']
    target_col = 'Target_TS'
    
    df['V8_Super_Prob'] = np.nan
    
    valid_idx = df.dropna(subset=meta_features).index
    if len(valid_idx) == 0:
        print("No valid meta features found.")
        return
        
    start_idx = valid_idx[0]
    initial_train_size = 52
    step_size = 10
    
    for i in range(start_idx + initial_train_size, len(df), step_size):
        train_end = i
        train_df = df.iloc[:train_end].dropna(subset=[target_col] + meta_features)
        if len(train_df) < 50: continue
            
        test_end = min(i + step_size, len(df))
        test_df = df.iloc[i:test_end].dropna(subset=meta_features)
        if len(test_df) == 0: continue
            
        X_train, y_train = train_df[meta_features], train_df[target_col]
        X_test = test_df[meta_features]
        
        if len(y_train.unique()) > 1:
            model = LogisticRegression(random_state=42)
            model.fit(X_train, y_train)
            df.loc[test_df.index, 'V8_Super_Prob'] = model.predict_proba(X_test)[:, 1]
        else:
            df.loc[test_df.index, 'V8_Super_Prob'] = y_train.iloc[0]
            
    df.to_csv('../outputs/SP500_V8_Meta_Toggling.csv', index=False)
    print("V8 Meta Toggling Complete.")

if __name__ == '__main__':
    run_meta_toggling()
