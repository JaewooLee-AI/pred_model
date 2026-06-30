import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt

def main():
    df = pd.read_csv('outputs/nasdaq_v4_labeled.csv', index_col='Date', parse_dates=True)
    
    # Load model and features
    model = xgb.XGBClassifier()
    model.load_model('models/nasdaq_v4_xgboost.json')
    
    with open('models/final_features.txt', 'r') as f:
        final_features = [line.strip() for line in f.readlines()]
        
    X_all = df[final_features]
    
    # Inference (predict_proba returns [prob_0, prob_1, prob_2])
    # Class 0: Hit Stop-Loss (Bear)
    # Class 1: Hit Take-Profit (Bull)
    # Class 2: Hit Time Limit (Sideways)
    probs = model.predict_proba(X_all)
    df['NASDAQ_V4_Bear_Prob'] = probs[:, 0]
    df['NASDAQ_V4_Bull_Prob'] = probs[:, 1]
    df['NASDAQ_V4_Side_Prob'] = probs[:, 2]
    
    # V-Shape Recovery Flag
    # Trigger: Prob of Bull goes from < 0.3 to > 0.7 within 2 weeks AND Vol_Delta_4W < 0
    df['Prob_Change_2W'] = df['NASDAQ_V4_Bull_Prob'] - df['NASDAQ_V4_Bull_Prob'].shift(2)
    df['V_Shape_Recovery_Flag'] = (
        (df['NASDAQ_V4_Bull_Prob'].shift(2) < 0.3) & 
        (df['NASDAQ_V4_Bull_Prob'] > 0.7) & 
        (df['Vol_Delta_4W'] < 0)
    ).astype(int)
    
    # Save the final inferred result
    df.to_csv('outputs/nasdaq_v4_final_inference.csv')
    print("Inference complete. Final outputs saved to outputs/nasdaq_v4_final_inference.csv")
    
    # Plotting for visual confirmation
    plt.figure(figsize=(15, 8))
    
    # Plot Close Price
    ax1 = plt.subplot(2, 1, 1)
    ax1.plot(df.index, df['NASDAQ_Close'], label='NASDAQ Close', color='blue')
    ax1.set_title('NASDAQ V4 (Triple-Barrier) Prediction Pipeline Results')
    ax1.set_ylabel('Price')
    ax1.legend(loc='upper left')
    ax1.grid(True)
    
    # Plot Probability
    ax2 = plt.subplot(2, 1, 2, sharex=ax1)
    ax2.plot(df.index, df['NASDAQ_V4_Bull_Prob'], label='Bull Regime (Hit TP) Probability', color='purple')
    ax2.plot(df.index, df['NASDAQ_V4_Bear_Prob'], label='Bear Regime (Hit SL) Probability', color='red', alpha=0.5)
    
    # Mark V-shape recovery points
    v_shape_dates = df[df['V_Shape_Recovery_Flag'] == 1].index
    for d in v_shape_dates:
        ax2.axvline(d, color='red', linestyle=':', alpha=0.5)
        
    ax2.set_ylabel('Probability')
    ax2.legend(loc='upper left')
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('outputs/NASDAQ_V4_Prediction_Chart.png')
    print("Saved chart to outputs/NASDAQ_V4_Prediction_Chart.png")

if __name__ == '__main__':
    main()
