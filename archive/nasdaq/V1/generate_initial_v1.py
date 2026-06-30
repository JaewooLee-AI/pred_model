import pandas as pd
import numpy as np
import xgboost as xgb
import os

# Create directories if they don't exist
os.makedirs('outputs', exist_ok=True)
os.makedirs('runs', exist_ok=True)

print("Loading NASDAQ data...")
df = pd.read_csv('../../V3/models/NASDAQ.csv')
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

# 1. KAMA Calculation (Fast=2, Slow=30 for hyper-sensitive tracking)
def calculate_kama(close, period=10, fast_ema=2, slow_ema=30):
    change = abs(close - close.shift(period))
    volatility = close.diff().abs().rolling(window=period).sum()
    er = change / volatility
    er = er.fillna(0)
    
    fast_sc = 2 / (fast_ema + 1)
    slow_sc = 2 / (slow_ema + 1)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
    
    kama = np.zeros_like(close)
    kama[:] = np.nan
    first_valid = close.first_valid_index()
    if first_valid is not None:
        kama[first_valid + period] = close.iloc[first_valid + period]
        for i in range(first_valid + period + 1, len(close)):
            kama[i] = kama[i-1] + sc.iloc[i] * (close.iloc[i] - kama[i-1])
            
    return pd.Series(kama, index=close.index)

df['KAMA_10'] = calculate_kama(df['NASDAQ_Close'], period=10, fast_ema=2, slow_ema=30)

# 2. Asymmetric Triple-Barrier Labeling (PT=2.0, SL=1.0)
def apply_asymmetric_triple_barrier(df, price_col='NASDAQ_Close', vol_col='NASDAQ_M1980_VOL4_F6', pt_mult=2.0, sl_mult=1.0, max_horizon=10):
    # If VOL4_F6 has nans, fill it with a rolling standard deviation proxy
    if vol_col not in df.columns or df[vol_col].isna().all():
        df['vol_proxy'] = df[price_col].pct_change().rolling(window=20).std()
    else:
        df['vol_proxy'] = df[vol_col]
        
    df['vol_proxy'] = df['vol_proxy'].bfill()
    
    labels = pd.Series(np.nan, index=df.index)
    for i in range(len(df) - max_horizon):
        price_0 = df.loc[i, price_col]
        vol_0 = df.loc[i, 'vol_proxy']
        
        # Exponential moving standard deviation could be used, but vol_proxy is already smooth
        pt_price = price_0 * (1 + pt_mult * vol_0)
        sl_price = price_0 * (1 - sl_mult * vol_0)
        
        path = df.loc[i+1 : i+max_horizon, price_col]
        
        hit_pt = path >= pt_price
        hit_sl = path <= sl_price
        
        if hit_pt.any() and hit_sl.any():
            idx_pt = hit_pt.idxmax()
            idx_sl = hit_sl.idxmax()
            if idx_pt < idx_sl:
                labels.loc[i] = 1.0 # Bull
            else:
                labels.loc[i] = 0.0 # Bear / Panic
        elif hit_pt.any():
            labels.loc[i] = 1.0
        elif hit_sl.any():
            labels.loc[i] = 0.0
        else:
            labels.loc[i] = 0.0 # Time horizon reached without hitting PT (Consolidation/Bearish)
            
    return labels

print("Applying Asymmetric Triple-Barrier Labeling...")
df['Target_Label'] = apply_asymmetric_triple_barrier(df)

# Drop initial nans
train_data = df.dropna(subset=['Target_Label']).copy()

# 3. Track A Baseline Training (M1980 only, Walk-Forward CV)
print("Training Track A (Macro Anchor)...")
features = ['NASDAQ_M1980_F24', 'NASDAQ_M1980_F12', 'NASDAQ_M1980_F6', 'NASDAQ_M1980_VOL4_F6']
# Check if these exist, else use whatever M1980 is available
m1980_cols = [c for c in train_data.columns if 'M1980' in c and c != 'NASDAQ_M1980_VOL4_F6']
if not m1980_cols: m1980_cols = features

X = train_data[m1980_cols + ['NASDAQ_M1980_VOL4_F6']].fillna(0)
y = train_data['Target_Label']

# Walk-Forward CV parameters
step_size = 52 # 1 year approx
train_window = 52 * 5 # 5 years

preds = np.zeros(len(train_data))
preds[:] = np.nan

model = xgb.XGBClassifier(
    n_estimators=100, 
    max_depth=3, 
    learning_rate=0.05, 
    random_state=42,
    scale_pos_weight=1.0 # Will be optimized in focal loss stage
)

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

train_data['Meta_Prob'] = preds
train_data['Meta_Signal'] = (train_data['Meta_Prob'] >= 0.5).astype(float)
train_data.loc[train_data['Meta_Prob'].isna(), 'Meta_Signal'] = np.nan

# Save outputs
train_data.to_csv('outputs/NASDAQ_V1_Initial_Ensemble.csv', index=False)
print("Saved Track A output to outputs/NASDAQ_V1_Initial_Ensemble.csv")
