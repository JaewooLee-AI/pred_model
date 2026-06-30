import pandas as pd
import numpy as np
import xgboost as xgb
import shap
import json
import os

print("Loading data for SHAP Pruning...")
df = pd.read_csv('outputs/NASDAQ_V1_Features.csv')
df['Date'] = pd.to_datetime(df['Date'])

# We focus on Track B data (post-2007) for SHAP pruning because it has M2000 features
track_b_data = df.dropna(subset=['NASDAQ_M2000_F6', 'Target_Label']).copy()

if len(track_b_data) < 100:
    print("Not enough Track B data. Skipping pruning.")
    with open('outputs/pruned_features.json', 'w') as f:
        json.dump([], f)
    exit()

# Features excluding Date, targets, etc.
exclude_cols = ['Date', 'Target_Label', 'Meta_Prob', 'Meta_Signal', 'vol_proxy', 'NASDAQ_Close', 'KAMA_10', 'Trend_Score_Final', 'NASDAQ_TwoTrack_State', 'Trend_Voting_Score', 'Trend_Weighted_Score']
feature_cols = [c for c in track_b_data.columns if c not in exclude_cols]

X = track_b_data[feature_cols].fillna(0)
y = track_b_data['Target_Label']

# Train temporary XGBoost model to get SHAP values
model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
model.fit(X, y)

# Compute SHAP
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)

# Calculate mean absolute SHAP value for each feature
if isinstance(shap_values, list):
    mean_shap = np.abs(shap_values[1]).mean(axis=0)
else:
    mean_shap = np.abs(shap_values).mean(axis=0)

shap_df = pd.DataFrame({'Feature': feature_cols, 'SHAP_Importance': mean_shap})
shap_df = shap_df.sort_values(by='SHAP_Importance', ascending=False).reset_index(drop=True)

print("Top 5 Features by SHAP:")
print(shap_df.head())

# Prune bottom 30% features
num_prune = int(len(shap_df) * 0.3)
pruned_features = shap_df.tail(num_prune)['Feature'].tolist()

print(f"\nPruning bottom {num_prune} features ({30}%):")
print(pruned_features)

with open('outputs/pruned_features.json', 'w') as f:
    json.dump(pruned_features, f)

print("Pruning complete.")
