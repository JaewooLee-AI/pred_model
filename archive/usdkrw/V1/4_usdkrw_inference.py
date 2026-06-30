import pandas as pd
import numpy as np
import xgboost as xgb

def main():
    df = pd.read_csv('outputs/usdkrw_labeled.csv', index_col='Date', parse_dates=True)
    
    # Load Global Model
    global_model = xgb.XGBClassifier()
    global_model.load_model('models/usdkrw_global_xgboost.json')
    with open('models/global_features.txt', 'r') as f:
        global_features = [line.strip() for line in f.readlines()]
        
    X_global_all = df[global_features].fillna(0)
    global_probs = global_model.predict_proba(X_global_all)
    
    # Load Local Model
    local_model = xgb.XGBClassifier()
    local_model.load_model('models/usdkrw_local_xgboost.json')
    with open('models/local_features.txt', 'r') as f:
        local_features = [line.strip() for line in f.readlines()]
        
    X_local_all = df[local_features].fillna(0)
    local_probs = local_model.predict_proba(X_local_all)
    
    # Synthesis
    # If M2000 is available (post-2008 or future), we use Ensemble: 0.4 Global + 0.6 Local
    # If M2000 is not available (1995-2007), we use 1.0 Global
    
    m2000_avail = df['M2000_Available'].values
    
    final_probs = np.zeros_like(global_probs)
    
    for i in range(len(df)):
        if m2000_avail[i] == 1:
            final_probs[i] = 0.4 * global_probs[i] + 0.6 * local_probs[i]
        else:
            final_probs[i] = global_probs[i]
            
    df['Final_Prob_Bear'] = final_probs[:, 0]
    df['Final_Prob_Bull'] = final_probs[:, 1]
    df['Final_Prob_Side'] = final_probs[:, 2]
    
    df['Global_Prob_Bull'] = global_probs[:, 1]
    df['Local_Prob_Bull'] = local_probs[:, 1]
    
    df['Primary_Signal'] = ((df['Final_Prob_Bull'] > df['Final_Prob_Bear']) & (df['Final_Prob_Bull'] > 0.4)).astype(int)
    
    df.to_csv('outputs/usdkrw_final_inference.csv')
    print("Dual Inference Complete. Saved to outputs/usdkrw_final_inference.csv")

if __name__ == '__main__':
    main()
