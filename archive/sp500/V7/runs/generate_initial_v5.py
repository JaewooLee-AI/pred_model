import pandas as pd
import numpy as np
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

def get_weights_ffd(d, thres=1e-4):
    w, k = [1.], 1
    while True:
        w_ = -w[-1] / k * (d - k + 1)
        if abs(w_) < thres: break
        w.append(w_)
        k += 1
    return np.array(w[::-1])

def frac_diff_ffd(series, d, thres=1e-4):
    w = get_weights_ffd(d, thres)
    width = len(w) - 1
    df = pd.Series(index=series.index, dtype=float)
    for i in range(width, len(series)):
        window = series.iloc[i-width:i+1].values
        if pd.isna(window).any(): continue
        df.iloc[i] = np.dot(w, window)
    return df

def calculate_kama(series, n=10, fast=2, slow=30):
    change = abs(series.diff(n))
    volatility = abs(series.diff()).rolling(n).sum()
    er = change / volatility
    fast_c = 2 / (fast + 1); slow_c = 2 / (slow + 1)
    sc = (er * (fast_c - slow_c) + slow_c) ** 2
    kama = pd.Series(index=series.index, dtype=float)
    first_valid = series.first_valid_index()
    if first_valid is None: return kama
    kama.loc[first_valid + n - 1] = series.loc[first_valid:first_valid + n - 1].mean()
    for i in range(first_valid + n, len(series)):
        prev_kama = kama.iloc[i-1]
        kama.iloc[i] = prev_kama + sc.iloc[i] * (series.iloc[i] - prev_kama)
    return kama

def run_initial_v5():
    print("Generating Initial V5 Predictions...")
    df = pd.read_csv('../../../V3/models/SP500.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    df['KAMA_10'] = calculate_kama(df['SP500_Close'], n=10, fast=2, slow=30)
    df['Target_KAMA'] = (df['SP500_Close'] > df['KAMA_10']).astype(int)
    df.loc[df['SP500_Close'].isna(), 'Target_KAMA'] = np.nan
    
    d_val = 0.5
    f_features = ['SP500_M1980_F6', 'SP500_M1980_F12', 'SP500_M1980_F24',
                  'SP500_M2000_F6', 'SP500_M2000_F12', 'SP500_M2000_F24',
                  'SP500_M1980_VOL4_F6']
    frac_features = []
    for col in f_features:
        if col in df.columns:
            df[col] = df[col].ffill()
            frac_col = f"{col}_Frac"
            df[frac_col] = frac_diff_ffd(df[col], d=d_val)
            frac_features.append(frac_col)
            
    df['Spread_A_F24_F6'] = df['SP500_M1980_F24_Frac'] - df['SP500_M1980_F6_Frac']
    df['Spread_A_F12_F6'] = df['SP500_M1980_F12_Frac'] - df['SP500_M1980_F6_Frac']
    df['Spread_B_F24_F6'] = df['SP500_M2000_F24_Frac'] - df['SP500_M2000_F6_Frac']
    df['Spread_B_F12_F6'] = df['SP500_M2000_F12_Frac'] - df['SP500_M2000_F6_Frac']
    df['Model_Spread_F6'] = df['SP500_M2000_F6_Frac'] - df['SP500_M1980_F6_Frac']
    df['Model_Spread_F12'] = df['SP500_M2000_F12_Frac'] - df['SP500_M1980_F12_Frac']
    df['Model_Spread_F24'] = df['SP500_M2000_F24_Frac'] - df['SP500_M1980_F24_Frac']

    track_a_features = ['SP500_M1980_F6_Frac', 'SP500_M1980_F12_Frac', 'SP500_M1980_F24_Frac',
                        'SP500_M1980_VOL4_F6_Frac', 'Spread_A_F24_F6', 'Spread_A_F12_F6']
                        
    track_b_features = track_a_features + ['SP500_M2000_F6_Frac', 'SP500_M2000_F12_Frac', 'SP500_M2000_F24_Frac',
                                         'Spread_B_F24_F6', 'Spread_B_F12_F6', 'Model_Spread_F6', 'Model_Spread_F12', 'Model_Spread_F24']
                                         
    df['Prob_A'] = np.nan
    df['Prob_B'] = np.nan
    
    target_col = 'Target_KAMA'
    initial_train_size = 200
    step_size = 10
    
    # Track A
    valid_a_idx = df.dropna(subset=[target_col] + track_a_features).index
    start_a = valid_a_idx[0]
    for i in range(start_a + initial_train_size, len(df), step_size):
        train_df = df.iloc[:i].dropna(subset=[target_col] + track_a_features)
        if len(train_df) < 50: continue
        test_end = min(i + step_size, len(df))
        test_df = df.iloc[i:test_end].dropna(subset=track_a_features)
        if len(test_df) == 0: continue
        X_train, y_train = train_df[track_a_features], train_df[target_col]
        spw_a = len(y_train[y_train == 0]) / len(y_train[y_train == 1]) if len(y_train[y_train == 1]) > 0 else 1.0
        model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, scale_pos_weight=spw_a, random_state=42)
        if len(y_train.unique()) > 1:
            model.fit(X_train, y_train)
            if i == start_a + initial_train_size:
                df.loc[train_df.index, 'Prob_A'] = model.predict_proba(X_train)[:, 1]
            df.loc[test_df.index, 'Prob_A'] = model.predict_proba(test_df[track_a_features])[:, 1]
        else:
            if i == start_a + initial_train_size:
                df.loc[train_df.index, 'Prob_A'] = y_train.iloc[0]
            df.loc[test_df.index, 'Prob_A'] = y_train.iloc[0]

    # Track B
    valid_b_idx = df.dropna(subset=[target_col] + track_b_features).index
    start_b = valid_b_idx[0]
    for i in range(start_b + initial_train_size, len(df), step_size):
        train_df = df.iloc[:i].dropna(subset=[target_col] + track_b_features)
        if len(train_df) < 50: continue
        test_end = min(i + step_size, len(df))
        test_df = df.iloc[i:test_end].dropna(subset=track_b_features)
        if len(test_df) == 0: continue
        X_train, y_train = train_df[track_b_features], train_df[target_col]
        spw_b = len(y_train[y_train == 0]) / len(y_train[y_train == 1]) if len(y_train[y_train == 1]) > 0 else 1.0
        model = xgb.XGBClassifier(n_estimators=100, max_depth=3, learning_rate=0.05, scale_pos_weight=spw_b, random_state=42)
        if len(y_train.unique()) > 1:
            model.fit(X_train, y_train)
            if i == start_b + initial_train_size:
                df.loc[train_df.index, 'Prob_B'] = model.predict_proba(X_train)[:, 1]
            df.loc[test_df.index, 'Prob_B'] = model.predict_proba(test_df[track_b_features])[:, 1]
        else:
            if i == start_b + initial_train_size:
                df.loc[train_df.index, 'Prob_B'] = y_train.iloc[0]
            df.loc[test_df.index, 'Prob_B'] = y_train.iloc[0]

    df['Meta_Prob'] = np.where(df['Prob_B'].isna(), df['Prob_A'], 0.3 * df['Prob_A'] + 0.7 * df['Prob_B'])
    df['Meta_Signal'] = (df['Meta_Prob'] >= 0.5).astype(float)
    
    out_df = df.dropna(subset=['Meta_Prob']).copy()
    out_df.to_csv('../outputs/SP500_V5_Initial_Ensemble.csv', index=False)
    print("Saved Initial V5 to SP500_V5_Initial_Ensemble.csv")

if __name__ == '__main__':
    run_initial_v5()
