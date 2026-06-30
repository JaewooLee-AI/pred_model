import pandas as pd
import numpy as np
import xgboost as xgb
import matplotlib.pyplot as plt

def main():
    df = pd.read_csv('outputs/nasdaq_v3_labeled.csv', index_col='Date', parse_dates=True)
    
    # Load model and features
    model = xgb.XGBClassifier()
    model.load_model('models/nasdaq_v3_xgboost.json')
    
    with open('models/final_features.txt', 'r') as f:
        final_features = [line.strip() for line in f.readlines()]
        
    X_all = df[final_features]
    
    # Inference (predict_proba returns [prob_0, prob_1])
    probs = model.predict_proba(X_all)[:, 1] # Probability of Bull Regime
    df['NASDAQ_V3_Bull_Prob'] = probs
    
    # V-Shape Recovery Flag
    # "만약 예측 확률이 하락(0.1)에서 1~2주 만에 급격히 상승(0.9)으로 전환되고, 
    # 동시에 입력 피처 중 VOL4_F6의 변동률이 꺾이는 모멘텀이 포착된다면 강력한 V자형 반등"
    # We define V-Shape trigger: Prob goes from < 0.3 to > 0.7 within 2 weeks AND Vol_Delta_4W < 0
    df['Prob_Change_2W'] = df['NASDAQ_V3_Bull_Prob'] - df['NASDAQ_V3_Bull_Prob'].shift(2)
    df['V_Shape_Recovery_Flag'] = (
        (df['NASDAQ_V3_Bull_Prob'].shift(2) < 0.3) & 
        (df['NASDAQ_V3_Bull_Prob'] > 0.7) & 
        (df['Vol_Delta_4W'] < 0)
    ).astype(int)
    
    # Save the final inferred result
    df.to_csv('outputs/nasdaq_v3_final_inference.csv')
    print("Inference complete. Final outputs saved to outputs/nasdaq_v3_final_inference.csv")
    
    # Plotting for visual confirmation
    plt.figure(figsize=(15, 8))
    
    # Plot Close Price
    ax1 = plt.subplot(2, 1, 1)
    ax1.plot(df.index, df['NASDAQ_Close'], label='NASDAQ Close', color='blue')
    ax1.set_title('NASDAQ V3 Prediction Pipeline Results')
    ax1.set_ylabel('Price')
    ax1.legend(loc='upper left')
    ax1.grid(True)
    
    # Plot Probability
    ax2 = plt.subplot(2, 1, 2, sharex=ax1)
    ax2.plot(df.index, df['NASDAQ_V3_Bull_Prob'], label='Bull Regime Probability', color='purple')
    ax2.axhline(0.5, color='gray', linestyle='--')
    
    # Mark V-shape recovery points
    v_shape_dates = df[df['V_Shape_Recovery_Flag'] == 1].index
    for d in v_shape_dates:
        ax2.axvline(d, color='red', linestyle=':', alpha=0.5)
        
    ax2.set_ylabel('Probability')
    ax2.legend(loc='upper left')
    ax2.grid(True)
    
    plt.tight_layout()
    plt.savefig('outputs/NASDAQ_V3_Prediction_Chart.png')
    print("Saved chart to outputs/NASDAQ_V3_Prediction_Chart.png")

if __name__ == '__main__':
    main()
