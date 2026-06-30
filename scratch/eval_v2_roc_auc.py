import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
import os

def evaluate_roc_auc():
    file_path = 'V2/models/SP500.csv'
    if not os.path.exists(file_path):
        print(f"Error: {file_path} not found.")
        return
        
    df = pd.read_csv(file_path, index_col=0, parse_dates=True)
    
    # Generate actual targets (Ground Truth)
    # Since scores are placed on the E_DATE (50 weeks after T_DATE), 
    # the prediction was: "Will the value today (E_DATE) be higher than 50 weeks ago (T_DATE)?"
    
    df['Actual_Close_Up'] = (df['SP500_Close'] > df['SP500_Close'].shift(50)).astype(int)
    df['Actual_Open_Up'] = (df['SP500_Open'] > df['SP500_Open'].shift(50)).astype(int)
    df['Actual_VOL_12_Close_Up'] = (df['SP500_VOL_12_Close'] > df['SP500_VOL_12_Close'].shift(50)).astype(int)
    df['Actual_VOL_12_Open_Up'] = (df['SP500_VOL_12_Open'] > df['SP500_VOL_12_Open'].shift(50)).astype(int)
    
    score_cols = [c for c in df.columns if 'SP500_M' in c and '_F' in c]
    
    results = []
    
    for col in score_cols:
        # Determine the correct target based on column name
        if 'VOL_12_Close' in col:
            target_col = 'Actual_VOL_12_Close_Up'
        elif 'VOL_12_Open' in col:
            target_col = 'Actual_VOL_12_Open_Up'
        elif 'Close' in col:
            target_col = 'Actual_Close_Up'
        elif 'Open' in col:
            target_col = 'Actual_Open_Up'
        else:
            continue
            
        raw_target = target_col.replace('Actual_', 'SP500_').replace('_Up', '')
        
        valid_mask = df[col].notna() & df[raw_target].notna() & df[raw_target].shift(50).notna()
        df_valid = df[valid_mask]
        
        if len(df_valid) == 0:
            continue
            
        y_true = df_valid[target_col]
        y_scores = df_valid[col] / 100.0 # Convert 0-100 to 0.0-1.0 probability
        
        try:
            auc = roc_auc_score(y_true, y_scores)
        except ValueError:
            auc = np.nan # In case of only 1 class present
            
        results.append({
            'Model': 'M1980' if 'M1980' in col else 'M2000',
            'Target': target_col.replace('Actual_', '').replace('_Up', ''),
            'Timeframe': col.split('_')[-1], # F6, F12, F24
            'ROC_AUC': round(auc, 4),
            'Valid_Samples': len(df_valid)
        })
        
    res_df = pd.DataFrame(results)
    res_df = res_df.sort_values(by=['Model', 'Target', 'Timeframe'])
    
    print("\n" + "="*50)
    print(" 🚀 ROC-AUC EVALUATION FOR V2 MODELS (SP500)")
    print("="*50)
    print("Note: ROC-AUC > 0.5 means predictive power. 1.0 is perfect.")
    print("-" * 50)
    print(res_df.to_string(index=False))
    
    print("-" * 50)
    print(f"Overall Average ROC-AUC: {res_df['ROC_AUC'].mean():.4f}")
    print("="*50 + "\n")

if __name__ == '__main__':
    evaluate_roc_auc()
