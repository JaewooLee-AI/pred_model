import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import roc_auc_score
import warnings
warnings.filterwarnings('ignore')

# 1. Load Data
df_1980 = pd.read_csv('docs/SP500_M1980.csv', index_col='Date', parse_dates=True)
df_2000 = pd.read_csv('docs/SP500_M2000.csv', index_col='Date', parse_dates=True)

# 2. Merge Data (Keep NaN for M2000)
df = df_1980.join(df_2000.drop(columns=['SP500_Close'], errors='ignore'), how='outer')
df = df.sort_index()
df['SP500_Close'] = df['SP500_Close'].ffill()

# 3. Define Targets
df['Target_12w'] = (df['SP500_Close'] > df['SP500_Close'].shift(12)).astype(int)

# 3.5 Create Derived Features
df['Spread_1980'] = df['SP500_M1980_F24'] - df['SP500_M1980_F12']
df['Spread_2000'] = df['SP500_M2000_F24'] - df['SP500_M2000_F12']
df['Spread_1980_MA4'] = df['Spread_1980'].rolling(4).mean()
df['Spread_2000_MA4'] = df['Spread_2000'].rolling(4).mean()
df['Momentum_1980'] = df['SP500_M1980_F12'].diff() + df['SP500_M1980_F24'].diff()
df['Combined_Spread'] = (df['Spread_1980'] + df['Spread_2000']) / 2.0

# 4. Define Features
features = [
    'SP500_M1980_F24', 'SP500_M1980_F12', 'SP500_M2000_F24', 'SP500_M2000_F12',
    'Spread_1980', 'Spread_2000', 'Spread_1980_MA4', 'Spread_2000_MA4',
    'Momentum_1980', 'Combined_Spread'
]
X = df[features]

targets = ['Target_12w']

print("XGBoost Cross-Validation ROC-AUC (Time Series Split)")
print("-" * 50)

tscv = TimeSeriesSplit(n_splits=5)

for target_name in targets:
    # Drop rows where target is NaN (e.g. shift(-50) at the end)
    valid_mask = df[target_name].notna()
    X_valid = X[valid_mask]
    y_valid = df.loc[valid_mask, target_name]
    
    auc_scores = []
    
    for train_index, test_index in tscv.split(X_valid):
        X_train, X_test = X_valid.iloc[train_index], X_valid.iloc[test_index]
        y_train, y_test = y_valid.iloc[train_index], y_valid.iloc[test_index]
        
        # XGBoost handles missing values automatically
        model = xgb.XGBClassifier(
            n_estimators=100, 
            max_depth=3, 
            learning_rate=0.05, 
            missing=np.nan,
            random_state=42
        )
        model.fit(X_train, y_train)
        
        preds = model.predict_proba(X_test)[:, 1]
        
        # Check if test set has only 1 class
        if len(np.unique(y_test)) > 1:
            auc = roc_auc_score(y_test, preds)
            auc_scores.append(auc)
            
    mean_auc = np.mean(auc_scores)
    print(f"Target: {target_name:<15} | Average OOF AUC: {mean_auc:.3f}")

print("-" * 50)
print("XGBoost Feature Importances (trained on full data for Target_12w):")
# Train on full valid data to see which features XGBoost relies on most
valid_mask = df['Target_12w'].notna()
model.fit(X[valid_mask], df.loc[valid_mask, 'Target_12w'])
importance = model.feature_importances_
for feat, imp in zip(features, importance):
    print(f"{feat:<20}: {imp:.3f}")
