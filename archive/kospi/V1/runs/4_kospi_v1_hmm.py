import pandas as pd
import numpy as np
from hmmlearn.hmm import GaussianHMM
import warnings
warnings.filterwarnings('ignore')

def run_hmm():
    print("Fitting 3-State Hidden Markov Model for KOSPI...")
    df = pd.read_csv('../outputs/KOSPI_V1_Advanced_Ensemble.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    
    # Calculate log returns
    df['Log_Return'] = np.log(df['KOSPI_Close'] / df['KOSPI_Close'].shift(1))
    
    # Feature for HMM: Returns and Volatility
    vol_col = 'KOSPI_M1980_VOL4_F6'
    hmm_df = df.dropna(subset=['Log_Return', vol_col])
    
    if len(hmm_df) < 50:
        print("Not enough data for HMM.")
        return
        
    X_hmm = np.column_stack([hmm_df['Log_Return'], hmm_df[vol_col]])
    
    model = GaussianHMM(n_components=3, covariance_type="full", n_iter=1000, random_state=42)
    model.fit(X_hmm)
    
    # We want to identify the states based on their means.
    # State 1 (Bull): Positive return, controlled volatility.
    # State 2 (Bear/Panic): Deep negative return, high volatility.
    # State 3 (Boxpi): Near-zero return, controlled/low volatility.
    
    means = model.means_
    ret_means = means[:, 0]
    vol_means = means[:, 1]
    
    # Identify Bear state (lowest return)
    bear_state = np.argmin(ret_means)
    
    # Identify Bull state (highest return)
    bull_state = np.argmax(ret_means)
    
    # The remaining state is Boxpi
    states = [0, 1, 2]
    states.remove(bear_state)
    states.remove(bull_state)
    box_state = states[0]
    
    # Predict probabilities for each state
    probs = model.predict_proba(X_hmm)
    
    df['HMM_Bull_Prob'] = np.nan
    df['HMM_Bear_Prob'] = np.nan
    df['HMM_Box_Prob'] = np.nan
    
    df.loc[hmm_df.index, 'HMM_Bull_Prob'] = probs[:, bull_state]
    df.loc[hmm_df.index, 'HMM_Bear_Prob'] = probs[:, bear_state]
    df.loc[hmm_df.index, 'HMM_Box_Prob'] = probs[:, box_state]
    
    out_path = '../outputs/KOSPI_V1_HMM.csv'
    df.to_csv(out_path, index=False)
    print(f"Saved HMM probabilities to {out_path}")

if __name__ == '__main__':
    run_hmm()
