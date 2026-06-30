import pandas as pd
import numpy as np
from hmmlearn import hmm

def main():
    df = pd.read_csv('outputs/nasdaq_v3_features.csv', index_col='Date', parse_dates=True)
    
    # We only fit HMM on dates where NASDAQ_Close is available
    df_valid = df.dropna(subset=['NASDAQ_Close']).copy()
    
    # Calculate log returns for HMM
    df_valid['Log_Ret'] = np.log(df_valid['NASDAQ_Close'] / df_valid['NASDAQ_Close'].shift(1))
    df_valid['Vol_4W'] = df_valid['Log_Ret'].rolling(4).std()
    
    # Drop NaNs from the beginning to fit HMM
    df_fit = df_valid.dropna(subset=['Log_Ret', 'Vol_4W']).copy()
    
    X = df_fit[['Log_Ret', 'Vol_4W']].values
    
    # Train 2-state Gaussian HMM
    np.random.seed(42)
    model = hmm.GaussianHMM(n_components=2, covariance_type="full", n_iter=100)
    model.fit(X)
    hidden_states = model.predict(X)
    
    # Identify which state is Bull (higher return, lower volatility)
    means = model.means_
    state_0_ret = means[0][0]
    state_1_ret = means[1][0]
    
    if state_0_ret > state_1_ret:
        bull_state = 0
    else:
        bull_state = 1
        
    # Map to 1 (Bull) and 0 (Bear)
    mapped_states = [1 if s == bull_state else 0 for s in hidden_states]
    df_fit['Target_Regime'] = mapped_states
    
    # Merge back to full dataframe
    df['Target_Regime'] = np.nan
    df.loc[df_fit.index, 'Target_Regime'] = df_fit['Target_Regime']
    
    # Fill early NaNs with mode (Bull usually)
    df['Target_Regime'] = df['Target_Regime'].bfill()
    
    # Save the labeled dataset
    df.to_csv('outputs/nasdaq_v3_labeled.csv')
    print("HMM Labeling complete. Saved to outputs/nasdaq_v3_labeled.csv")

if __name__ == '__main__':
    main()
