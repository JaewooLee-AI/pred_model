import pandas as pd
import numpy as np
import xgboost as xgb
import json
import os

print("Loading features and pruned list...")
df = pd.read_csv('outputs/NASDAQ_V1_Features.csv')
df['Date'] = pd.to_datetime(df['Date'])

pruned_features = []
if os.path.exists('outputs/pruned_features.json'):
    with open('outputs/pruned_features.json', 'r') as f:
        pruned_features = json.load(f)

# Track B data (M2000 available)
track_b_mask = df['NASDAQ_M2000_F6'].notna()
train_data = df[track_b_mask & df['Target_Label'].notna()].copy()

exclude_cols = ['Date', 'Target_Label', 'Meta_Prob', 'Meta_Signal', 'vol_proxy', 'NASDAQ_Close', 'KAMA_10', 'Trend_Score_Final', 'NASDAQ_TwoTrack_State', 'Trend_Voting_Score', 'Trend_Weighted_Score']
feature_cols = [c for c in train_data.columns if c not in exclude_cols and c not in pruned_features]

X = train_data[feature_cols].fillna(0)
y = train_data['Target_Label']

# Walk-Forward CV for Track B
step_size = 52
train_window = 52 * 3 # 3 years for Track B

preds = np.zeros(len(train_data))
preds[:] = np.nan

model = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42)

for i in range(train_window, len(train_data), step_size):
    start_train = max(0, i - train_window)
    end_train = i
    end_test = min(i + step_size, len(train_data))
    
    X_train, y_train = X.iloc[start_train:end_train], y.iloc[start_train:end_train]
    X_test = X.iloc[end_train:end_test]
    
    if len(np.unique(y_train)) > 1:
        model.fit(X_train, y_train)
        preds[end_train:end_test] = model.predict_proba(X_test)[:, 1]
    else:
        preds[end_train:end_test] = 0.5

train_data['Track_B_Prob'] = preds

# Merge back to original df
df = df.merge(train_data[['Date', 'Track_B_Prob']], on='Date', how='left')

# Intermediate Advanced Ensemble (just a simple average for now, step 5 will do meta-classifier)
df['Advanced_Prob'] = df[['Meta_Prob', 'Track_B_Prob']].mean(axis=1)
df['Advanced_Signal'] = (df['Advanced_Prob'] >= 0.5).astype(float)

df.to_csv('outputs/NASDAQ_V1_Advanced_Ensemble.csv', index=False)
print("Track B and Advanced Ensemble saved to outputs/NASDAQ_V1_Advanced_Ensemble.csv")
