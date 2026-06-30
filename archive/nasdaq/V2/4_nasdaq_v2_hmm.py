import pandas as pd
import numpy as np
from hmmlearn import hmm
from scipy.signal import medfilt
import warnings
import os

warnings.filterwarnings('ignore')

print("Loading data for HMM...")
df = pd.read_csv('outputs/NASDAQ_V2_Advanced_Ensemble.csv')
df['Date'] = pd.to_datetime(df['Date'])
df.sort_values('Date', inplace=True)

df['Weekly_Return'] = df['NASDAQ_Close'].pct_change()
df['vol_for_hmm'] = df['NASDAQ_M1980_VOL4_F6'].bfill()

hmm_data = df[['Weekly_Return', 'vol_for_hmm']].dropna().copy()

print("Training 4-State Gaussian HMM...")
model = hmm.GaussianHMM(n_components=4, covariance_type="full", n_iter=1000, random_state=42)
model.fit(hmm_data)

raw_hidden_states = model.predict(hmm_data)
state_probs = model.predict_proba(hmm_data)

# Apply Median Filtering (Window=3) to prevent fragmentation
print("Applying Median Filter to HMM states...")
smoothed_hidden_states = medfilt(raw_hidden_states, kernel_size=3).astype(int)

hmm_data['State'] = smoothed_hidden_states

state_stats = hmm_data.groupby('State').agg({'Weekly_Return': ['mean', 'std'], 'vol_for_hmm': 'mean'})
state_stats.columns = ['Return_Mean', 'Return_Std', 'Vol_Mean']
print("\nSmoothed HMM State Statistics:")
print(state_stats)

sorted_states = state_stats.sort_values(by='Return_Mean')
bear_state = sorted_states.index[0]
hyper_rally_state = sorted_states.index[-1]

middle_states = sorted_states.index[1:3]
if state_stats.loc[middle_states[0], 'Return_Mean'] < state_stats.loc[middle_states[1], 'Return_Mean']:
    consolidation_state = middle_states[0]
    bull_state = middle_states[1]
else:
    consolidation_state = middle_states[1]
    bull_state = middle_states[0]

hmm_data['HMM_Bear_Prob'] = state_probs[:, bear_state]
hmm_data['HMM_Bull_Prob'] = state_probs[:, bull_state]
hmm_data['HMM_Consolidation_Prob'] = state_probs[:, consolidation_state]
hmm_data['HMM_HyperRally_Prob'] = state_probs[:, hyper_rally_state]

print(f"Mapped States - Bear: {bear_state}, Bull: {bull_state}, Consolidation: {consolidation_state}, Hyper-Rally: {hyper_rally_state}")

df = df.merge(hmm_data[['HMM_Bear_Prob', 'HMM_Bull_Prob', 'HMM_Consolidation_Prob', 'HMM_HyperRally_Prob']], left_index=True, right_index=True, how='left')

df[['HMM_Bear_Prob', 'HMM_Bull_Prob', 'HMM_Consolidation_Prob', 'HMM_HyperRally_Prob']] = df[['HMM_Bear_Prob', 'HMM_Bull_Prob', 'HMM_Consolidation_Prob', 'HMM_HyperRally_Prob']].fillna(0.25)

df.to_csv('outputs/NASDAQ_V2_HMM.csv', index=False)
print("Saved Smoothed HMM outputs to outputs/NASDAQ_V2_HMM.csv")
