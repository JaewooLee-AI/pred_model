import pandas as pd
import numpy as np
import os

def add_volatility_features(filepath):
    print(f"Processing {filepath}...")
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return
        
    df = pd.read_csv(filepath)
    
    # Calculate 20-day annualized historical volatility
    # VOL_4_Close
    df['VOL_4_Close'] = (df['Close'].pct_change().rolling(window=20).std() * np.sqrt(252) * 100)
    df['VOL_4_Close'] = df['VOL_4_Close'].bfill()
    
    # VOL_4_Open
    df['VOL_4_Open'] = (df['Open'].pct_change().rolling(window=20).std() * np.sqrt(252) * 100)
    df['VOL_4_Open'] = df['VOL_4_Open'].bfill()
    
    df.to_csv(filepath, index=False)
    print(f"✅ Successfully added VOL_4_Open and VOL_4_Close to {filepath}")

if __name__ == "__main__":
    files_to_process = [
        '/Users/jwlee/project/pred_model/V3/datasets/10yusy_b_d_1980.csv',
        '/Users/jwlee/project/pred_model/V3/datasets/10yusy_b_d_2000.csv'
    ]
    
    for f in files_to_process:
        add_volatility_features(f)
