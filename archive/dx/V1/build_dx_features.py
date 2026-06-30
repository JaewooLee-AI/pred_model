import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
import warnings
warnings.filterwarnings('ignore')

def build_features():
    print("DX Feature Engineering...")
    try:
        df = pd.read_csv('../../V3/models/DX.csv')
    except Exception as e:
        print(f"Error loading data: {e}")
        return

    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # 1. M2000 Imputation using Transfer Learning (Ridge Regression)
    m2000_cols = [c for c in df.columns if 'M2000' in c]
    m1980_cols = [c for c in df.columns if 'M1980' in c and c not in ['Date']]
    
    if len(m2000_cols) > 0:
        df['Is_M2000_Missing'] = df[m2000_cols[0]].isna().astype(int)
        
        if len(m1980_cols) > 0:
            print("Imputing missing M2000 features using M1980 Transfer Learning...")
            for c in m2000_cols:
                train_mask = df[c].notna() & df[m1980_cols].notna().all(axis=1)
                impute_mask = df[c].isna() & df[m1980_cols].notna().all(axis=1)
                
                if train_mask.sum() > 50 and impute_mask.sum() > 0:
                    reg = Ridge(alpha=1.0)
                    X_train = df.loc[train_mask, m1980_cols].fillna(0)
                    y_train = df.loc[train_mask, c]
                    reg.fit(X_train, y_train)
                    
                    X_impute = df.loc[impute_mask, m1980_cols].fillna(0)
                    df.loc[impute_mask, c] = reg.predict(X_impute)
                else:
                    df[c] = df[c].fillna(-999)
        else:
            for c in m2000_cols:
                df[c] = df[c].fillna(-999)
    else:
        print("Warning: M2000 columns not found.")
        
    # 2. Synthetic Proxy Close for Future Window
    if 'DX_Close' in df.columns and 'DX_M1980_F6' in df.columns:
        proxy_mask = df['DX_Close'].isna() & df['DX_M1980_F6'].notna()
        valid_closes = df.loc[~proxy_mask, 'DX_Close']
        
        if not valid_closes.empty and proxy_mask.sum() > 0:
            print("Generating Synthetic Proxy Close for Future Window...")
            last_close = valid_closes.iloc[-1]
            returns = valid_closes.pct_change().fillna(0)
            roll_vol = returns.rolling(20, min_periods=5).std().iloc[-1]
            if pd.isna(roll_vol) or roll_vol == 0:
                roll_vol = 0.015
            
            alpha = 1.0 # Scaling factor
            
            for i in df[proxy_mask].index:
                f6 = df.loc[i, 'DX_M1980_F6']
                direction = (f6 - 50.0) / 50.0
                new_close = last_close * (1 + alpha * direction * roll_vol)
                df.loc[i, 'DX_Close'] = new_close
                last_close = new_close
        
    # 3. Structural Spread Features
    if 'DX_M1980_F12' in df.columns and 'DX_M1980_F6' in df.columns:
        df['Term_Spread'] = df['DX_M1980_F6'] - df['DX_M1980_F12'] # As per PDF: M1980_F6 - M1980_F12
        
    if 'DX_M1980_F24' in df.columns and 'DX_M1980_F12' in df.columns:
        df['MidLong_Spread'] = df['DX_M1980_F12'] - df['DX_M1980_F24'] # As per PDF: M1980_F12 - M1980_F24
    
    if 'DX_M2000_F6' in df.columns and 'DX_M1980_F6' in df.columns:
        df['Model_Divergence'] = df['DX_M2000_F6'] - df['DX_M1980_F6'] # As per PDF
        
    if 'DX_M1980_VOL4_F6' in df.columns and 'DX_M1980_F6' in df.columns:
        vol = df['DX_M1980_VOL4_F6'].replace(0, 0.01)
        df['Vol_Adjusted_Momentum'] = df['DX_M1980_F6'] / vol # As per PDF

    # 4. Liquidity Regime Clustering (K-Means on VOL4_F6)
    if 'DX_M1980_VOL4_F6' in df.columns:
        vol_data = df['DX_M1980_VOL4_F6'].fillna(df['DX_M1980_VOL4_F6'].median()).values.reshape(-1, 1)
        kmeans = KMeans(n_clusters=3, random_state=42)
        clusters = kmeans.fit_predict(vol_data)
        
        centers = kmeans.cluster_centers_.flatten()
        sorted_indices = np.argsort(centers)
        mapping = {sorted_indices[i]: i for i in range(3)}
        df['Liquidity_Regime'] = np.array([mapping[c] for c in clusters])
        
    df = df.fillna(0)
    
    output_path = 'outputs/DX_Enriched.csv'
    df.to_csv(output_path, index=False)
    print(f"Feature engineering complete. Saved to {output_path}")

if __name__ == "__main__":
    build_features()
