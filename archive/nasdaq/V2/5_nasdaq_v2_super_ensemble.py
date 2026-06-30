import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from scipy.stats import zscore
import os

print("Loading data for Super Ensemble...")
df = pd.read_csv('outputs/NASDAQ_V2_HMM.csv')
df['Date'] = pd.to_datetime(df['Date'])

train_data = df.dropna(subset=['Meta_Prob', 'Track_B_Prob', 'Target_Label']).copy()

meta_features = ['Meta_Prob', 'Track_B_Prob', 'HMM_Bear_Prob', 'HMM_Bull_Prob', 'HMM_Consolidation_Prob', 'HMM_HyperRally_Prob']

X = train_data[meta_features].fillna(0.5)
y = train_data['Target_Label']

meta_clf = LogisticRegression(class_weight='balanced', random_state=42)

step_size = 52
train_window = 52 * 5

preds = np.zeros(len(train_data))
preds[:] = np.nan

for i in range(train_window, len(train_data), step_size):
    start_train = max(0, i - train_window)
    end_train = i
    end_test = min(i + step_size, len(train_data))
    
    X_train, y_train = X.iloc[start_train:end_train], y.iloc[start_train:end_train]
    X_test = X.iloc[end_train:end_test]
    
    if len(np.unique(y_train)) > 1:
        meta_clf.fit(X_train, y_train)
        preds[end_train:end_test] = meta_clf.predict_proba(X_test)[:, 1]
    else:
        preds[end_train:end_test] = 0.5

train_data['Super_Prob_Raw'] = preds
df = df.merge(train_data[['Date', 'Super_Prob_Raw']], on='Date', how='left')

print("Applying V2 Dynamic Toggling (Downside-Vol Fallback Logic)...")

# Calculate Downside Volatility Z-Score
df['Downside_Vol_Z'] = zscore(df['Downside_Vol_20'].bfill().ffill())

df['Super_Prob'] = df['Super_Prob_Raw']

# Fallback 1: Downside Volatility Explosion (Panic Selling) -> Force Track A
tail_risk_mask = df['Downside_Vol_Z'] > 2.0
df.loc[tail_risk_mask, 'Super_Prob'] = df.loc[tail_risk_mask, 'Meta_Prob']

# Fallback 2: Hyper Rally (Low Downside Vol, High Momentum) -> Force Track B
# Simulated Dynamic PT: Track B naturally captures longer trends. 
# By forcing Track B here, we effectively bypass the early 1.5 PT cut-off of the baseline.
hyper_rally_mask = (df['HMM_HyperRally_Prob'] > 0.4) & (df['Downside_Vol_Z'] < 1.0)
df.loc[hyper_rally_mask, 'Super_Prob'] = df.loc[hyper_rally_mask, 'Track_B_Prob'] * 0.8 + df.loc[hyper_rally_mask, 'Meta_Prob'] * 0.2

df['Super_Signal'] = (df['Super_Prob'] >= 0.5).astype(float)
df.loc[df['Super_Prob'].isna(), 'Super_Signal'] = np.nan

df.to_csv('outputs/NASDAQ_V2_Final_Export.csv', index=False)
print("NASDAQ V2 Pipeline Completed! Exported to outputs/NASDAQ_V2_Final_Export.csv")
