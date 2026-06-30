import os
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score
import warnings
warnings.filterwarnings('ignore')

def compute_kama(price, n=10, fast_n=2, slow_n=30):
    change = abs(price.diff(n))
    volatility = price.diff().abs().rolling(n).sum()
    er = change / (volatility + 1e-8)
    fast_sc = 2 / (fast_n + 1)
    slow_sc = 2 / (slow_n + 1)
    sc = (er * (fast_sc - slow_sc) + slow_sc) ** 2
    kama = np.zeros_like(price)
    kama[:] = np.nan
    first_valid = price.first_valid_index()
    if first_valid is None: return pd.Series(kama, index=price.index)
    first_idx = price.index.get_loc(first_valid)
    if first_idx + n < len(price):
        kama[first_idx + n - 1] = price.iloc[first_idx : first_idx+n].mean()
    for i in range(first_idx + n, len(price)):
        if pd.isna(sc.iloc[i]) or pd.isna(kama[i-1]):
            kama[i] = price.iloc[i] if pd.isna(kama[i-1]) else kama[i-1]
        else:
            kama[i] = kama[i-1] + sc.iloc[i] * (price.iloc[i] - kama[i-1])
    return pd.Series(kama, index=price.index)

def triple_barrier_meta_labeling(df, price_col='SP500_Close', side_col='Primary_Side', t_horizon=12, pt_mult=2.0, sl_mult=2.0):
    prices = df[price_col].values
    sides = df[side_col].values
    volatility = df['Rolling_Vol_20'].values
    n = len(prices)
    meta_labels = np.full(n, np.nan)
    for t in range(n):
        if pd.isna(prices[t]) or pd.isna(volatility[t]) or pd.isna(sides[t]):
            continue
        p_t = prices[t]
        vol_t = volatility[t]
        side = sides[t]
        upper_barrier = p_t * (1 + vol_t * pt_mult)
        lower_barrier = p_t * (1 - vol_t * sl_mult)
        end_idx = min(t + t_horizon, n - 1)
        success = 0
        for i in range(t + 1, end_idx + 1):
            if pd.isna(prices[i]):
                break
            p_i = prices[i]
            if p_i >= upper_barrier:
                if side == 1: success = 1
                else: success = 0
                break
            elif p_i <= lower_barrier:
                if side == -1: success = 1
                else: success = 0
                break
        meta_labels[t] = success
    return meta_labels

def run_model_pipeline(df, features, model_name):
    # Ensure correct time indexing
    df['Time_Index'] = np.arange(len(df))
    
    # 1. Train-Test Split (Historical ends at 2026-06-18)
    train_mask = (df.index <= '2026-06-18') & df['SP500_Close'].notna() & df[features].notna().all(axis=1)
    
    X_train = df.loc[train_mask, features]
    y_train = df.loc[train_mask, 'SP500_Close']
    
    # 2. Train Hybrid Model
    base_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    base_model.fit(X_train, y_train)
    base_pred_train = base_model.predict(X_train)
    
    residuals = y_train - base_pred_train
    xgb_reg = xgb.XGBRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, n_jobs=-1)
    xgb_reg.fit(X_train, residuals)
    
    # 3. Predict for all dates
    X_all_filled = df[features].ffill().fillna(0)
    base_pred_all = base_model.predict(X_all_filled)
    residual_pred_all = xgb_reg.predict(X_all_filled)
    df['Predicted_Close'] = base_pred_all + residual_pred_all
    df['Primary_Side'] = np.where(df['Predicted_Close'].diff() > 0, 1, -1)
    
    # Print coefficients
    if hasattr(base_model.steps[1][1], 'coef_'):
        print(f"\n[{model_name}] Ridge Coefficients:")
        for f, coef in zip(features, base_model.steps[1][1].coef_):
            print(f"  - {f}: {coef:.4f}")
            
    # 4. Train Meta Labeling Classifier
    df['Rolling_Vol_20'] = df['SP500_Close'].pct_change().rolling(window=20).std()
    df['Meta_Target'] = triple_barrier_meta_labeling(
        df, 
        price_col='SP500_Close', 
        side_col='Primary_Side',
        t_horizon=12, 
        pt_mult=2.0, 
        sl_mult=2.0
    )
    
    train_mask_meta = df['Meta_Target'].notna()
    X_train_meta = df.loc[train_mask_meta, features]
    y_train_meta = df.loc[train_mask_meta, 'Meta_Target']
    
    meta_model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42, n_jobs=-1, eval_metric='logloss')
    meta_model.fit(X_train_meta, y_train_meta)
    df['Meta_Probability'] = meta_model.predict_proba(X_all_filled)[:, 1]
    
    # Optimize threshold
    best_threshold = 0.5
    best_f1 = -1
    y_true_train = y_train_meta.values
    probs_train = df.loc[train_mask_meta, 'Meta_Probability'].values
    
    for t in np.arange(0.40, 0.91, 0.01):
        y_pred_temp = (probs_train >= t).astype(int)
        score = f1_score(y_true_train, y_pred_temp, pos_label=1, zero_division=0)
        if score > best_f1:
            best_f1 = score
            best_threshold = t
            
    df['Final_Signal'] = np.where(df['Meta_Probability'] >= best_threshold, df['Primary_Side'], 0)
    print(f"[{model_name}] Threshold: {best_threshold:.2f} | In-Sample F1: {best_f1*100:.2f}%")
    
    return df[['Predicted_Close', 'Primary_Side', 'Meta_Probability', 'Final_Signal']].copy()

def main():
    base_dir = "/Users/jwlee/project/pred_model"
    rebuilt_path = os.path.join(base_dir, "data", "rebuilt", "SP500.csv")
    df = pd.read_csv(rebuilt_path, index_col='Date', parse_dates=True).sort_index()
    
    # 1. Base Feature Engineering
    df['KAMA_10'] = compute_kama(df['SP500_Close'], n=10)
    df['Dist_KAMA'] = (df['SP500_Close'] / df['KAMA_10']) - 1
    df['Time_Index'] = np.arange(len(df))
    
    # 2. Baseline V16 Features
    df['Spread_M1980_F24_F12'] = df['SP500_M1980_F24'] - df['SP500_M1980_F12']
    df['Spread_M2000_F24_F12'] = df['SP500_M2000_F24'] - df['SP500_M2000_F12']
    df['Spread_Consensus_F12'] = df['SP500_M2000_F12'] - df['SP500_M1980_F12']
    df['Spread_Consensus_F24'] = df['SP500_M2000_F24'] - df['SP500_M1980_F24']
    
    features_baseline = [
        'Time_Index',
        'SP500_M1980_F12', 'SP500_M1980_F24',
        'SP500_M2000_F12', 'SP500_M2000_F24',
        'Spread_M1980_F24_F12', 'Spread_M2000_F24_F12',
        'Spread_Consensus_F12', 'Spread_Consensus_F24',
        'Dist_KAMA'
    ]
    
    # 3. Consensus Feature Engineering
    df['Consensus_F12'] = (df['SP500_M1980_F12'] + df['SP500_M2000_F12']) / 2.0
    df['Consensus_F24'] = (df['SP500_M1980_F24'] + df['SP500_M2000_F24']) / 2.0
    df['Spread_Consensus_24_12'] = df['Consensus_F24'] - df['Consensus_F12']
    df['Velocity_Consensus_F12'] = df['Consensus_F12'] - df['Consensus_F12'].shift(4)
    df['Velocity_Consensus_F24'] = df['Consensus_F24'] - df['Consensus_F24'].shift(4)
    df['Bull_Agreement_F12'] = np.minimum(df['SP500_M1980_F12'], df['SP500_M2000_F12'])
    
    features_consensus = [
        'Time_Index',
        'Consensus_F12', 'Consensus_F24',
        'Spread_Consensus_24_12',
        'Velocity_Consensus_F12', 'Velocity_Consensus_F24',
        'Bull_Agreement_F12',
        'Dist_KAMA'
    ]
    
    # Run pipelines
    res_baseline = run_model_pipeline(df.copy(), features_baseline, "Baseline V16 Model")
    res_consensus = run_model_pipeline(df.copy(), features_consensus, "Consensus Feature Model")
    
    # Compare Future Predictions (2026-07-03 to 2027-06-03)
    future_start = '2026-07-03'
    future_end = '2027-06-03'
    
    comp_df = pd.DataFrame(index=res_baseline.loc[future_start:future_end].index)
    comp_df['Base_Pred'] = res_baseline.loc[future_start:future_end, 'Predicted_Close']
    comp_df['Cons_Pred'] = res_consensus.loc[future_start:future_end, 'Predicted_Close']
    comp_df['Base_Side'] = res_baseline.loc[future_start:future_end, 'Primary_Side']
    comp_df['Cons_Side'] = res_consensus.loc[future_start:future_end, 'Primary_Side']
    comp_df['Base_Prob'] = res_baseline.loc[future_start:future_end, 'Meta_Probability']
    comp_df['Cons_Prob'] = res_consensus.loc[future_start:future_end, 'Meta_Probability']
    comp_df['Base_Signal'] = res_baseline.loc[future_start:future_end, 'Final_Signal']
    comp_df['Cons_Signal'] = res_consensus.loc[future_start:future_end, 'Final_Signal']
    
    print("\n==========================================================================")
    # Print week-by-week comparison table
    print(" WEEK-BY-WEEK FORECAST COMPARISON: BASELINE vs. CONSENSUS FEATURE MODEL")
    print("==========================================================================")
    print(comp_df.to_string())
    
    # Signal counts
    print("\n### SIGNAL GENERATION SUMMARY:")
    print(f"Baseline Buy signals: {len(comp_df[comp_df['Base_Signal'] == 1])}")
    print(f"Baseline Sell signals: {len(comp_df[comp_df['Base_Signal'] == -1])}")
    print(f"Consensus Model Buy signals: {len(comp_df[comp_df['Cons_Signal'] == 1])}")
    print(f"Consensus Model Sell signals: {len(comp_df[comp_df['Cons_Signal'] == -1])}")

if __name__ == '__main__':
    main()
