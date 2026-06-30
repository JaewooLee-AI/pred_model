import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
import warnings
warnings.filterwarnings('ignore')

def run_super_ensemble():
    print("Loading V5 Initial & Advanced Predictions, plus V5 Features...")
    
    df_init = pd.read_csv('../outputs/SP500_V5_Initial_Ensemble.csv')
    df_adv = pd.read_csv('../outputs/SP500_V5_Advanced_Ensemble.csv')
    df_feat = pd.read_csv('../outputs/SP500_V5_Features.csv')
    
    # We only need specific columns
    df_init = df_init[['Date', 'SP500_Close', 'KAMA_10', 'Target_KAMA', 'Meta_Prob']].rename(columns={'Meta_Prob': 'Prob_Initial'})
    df_adv = df_adv[['Date', 'Meta_Prob']].rename(columns={'Meta_Prob': 'Prob_Advanced'})
    df_feat = df_feat[['Date', 'HMM_Bull_Prob', 'SP500_M1980_VOL4_F6_Frac', 'SP500_M1980_VOL4_F6_Frac_std_10']]
    
    # Merge all
    df = pd.merge(df_init, df_adv, on='Date', how='inner')
    df = pd.merge(df, df_feat, on='Date', how='inner')
    
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Calculate Volatility Spike (is it above its own historical mean + 1 std)
    # Using an expanding window to avoid look-ahead bias
    df['Vol_Expanding_Mean'] = df['SP500_M1980_VOL4_F6_Frac'].expanding().mean()
    df['Vol_Expanding_Std'] = df['SP500_M1980_VOL4_F6_Frac'].expanding().std()
    df['Vol_Z_Score'] = (df['SP500_M1980_VOL4_F6_Frac'] - df['Vol_Expanding_Mean']) / df['Vol_Expanding_Std'].replace(0, 1)
    
    meta_features = ['Prob_Initial', 'Prob_Advanced', 'HMM_Bull_Prob', 'Vol_Z_Score', 'SP500_M1980_VOL4_F6_Frac_std_10']
    
    # We keep rows where meta_features exist. Target_KAMA will be NaN for the future.
    df = df.dropna(subset=meta_features).copy()
    
    df['Super_Prob'] = np.nan
    
    # Walk-Forward Stacking
    initial_train_size = 52
    step_size = 10
    
    for i in range(initial_train_size, len(df), step_size):
        train_df = df.iloc[:i].dropna(subset=['Target_KAMA'])
        if len(train_df) < 50: continue
            
        test_end = min(i + step_size, len(df))
        test_df = df.iloc[i:test_end]
        
        X_train, y_train = train_df[meta_features], train_df['Target_KAMA']
        
        if len(y_train.unique()) > 1:
            # We use Logistic Regression for smooth blending without overfitting
            # class_weight='balanced' gives a bit of defensive bias back if needed, 
            # but let's use standard first to trust the probabilities.
            model = LogisticRegression(random_state=42)
            model.fit(X_train, y_train)
            
            if i == initial_train_size:
                df.loc[train_df.index, 'Super_Prob'] = model.predict_proba(X_train)[:, 1]
            df.loc[test_df.index, 'Super_Prob'] = model.predict_proba(test_df[meta_features])[:, 1]
            
            # Print blending weights for transparency
            if i == initial_train_size or i == len(df) - step_size:
                print(f"[{df.iloc[i]['Date'].date()}] L1 Stacking Weights: Initial={model.coef_[0][0]:.3f}, Adv={model.coef_[0][1]:.3f}, HMM={model.coef_[0][2]:.3f}, Vol_Z={model.coef_[0][3]:.3f}")
        else:
            if i == initial_train_size:
                df.loc[train_df.index, 'Super_Prob'] = y_train.iloc[0]
            df.loc[test_df.index, 'Super_Prob'] = y_train.iloc[0]
            
    df['Super_Meta_Signal'] = (df['Super_Prob'] >= 0.5).astype(float)
    
    out_df = df.dropna(subset=['Super_Prob']).copy()
    out_df.to_csv('../outputs/SP500_V6_Super_Ensemble.csv', index=False)
    print(f"Saved V6 Super Ensemble to SP500_V6_Super_Ensemble.csv, shape: {out_df.shape}")

if __name__ == '__main__':
    run_super_ensemble()
