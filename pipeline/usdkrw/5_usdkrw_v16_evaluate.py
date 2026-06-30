import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score

def main():
    # Load final output dataset
    df = pd.read_csv('outputs/usdkrw_v16_final.csv', index_col='Date', parse_dates=True)
    
    # Load optimized threshold
    with open('models/meta_threshold.txt', 'r') as f:
        threshold = float(f.readline().strip())
        
    print(f"Loaded Optimized Meta Threshold: {threshold:.2f}\n")
    
    # ------------------ 1. Evaluate Historical Performance ------------------
    train_mask = df['Meta_Target'].notna()
    train_df = df[train_mask]
    
    y_true = train_df['Meta_Target'].values.astype(int)
    probs = train_df['Meta_Probability'].values
    y_pred = (probs >= threshold).astype(int)
    
    print("==================================================")
    print("       USDKRW V16 Historical Model Performance     ")
    print("==================================================")
    print(f"Evaluation Period: {train_df.index.min().strftime('%Y-%m-%d')} to {train_df.index.max().strftime('%Y-%m-%d')} ({len(train_df)} weeks)")
    print(f"Success (Take-Profit hit) count: {sum(y_true == 1)}")
    print(f"Failure (Stop-Loss/Time hit) count: {sum(y_true == 0)}")
    print("--------------------------------------------------")
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
    rec = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
    f1 = f1_score(y_true, y_pred, pos_label=1, zero_division=0)
    
    print(f"Model In-Sample Accuracy: {acc*100:.2f}%")
    print(f"Model In-Sample Precision (Success class): {prec*100:.2f}%")
    print(f"Model In-Sample Recall (Success class): {rec*100:.2f}%")
    print(f"Model In-Sample F1-Score (Success class): {f1*100:.2f}%")
    print("--------------------------------------------------")
    
    # Trading Strategy Metrics (In-Sample)
    trades_mask = train_df['Meta_Probability'] >= threshold
    n_trades = trades_mask.sum()
    successful_trades = (train_df.loc[trades_mask, 'Meta_Target'] == 1).sum()
    unsuccessful_trades = (train_df.loc[trades_mask, 'Meta_Target'] == 0).sum()
    win_rate = successful_trades / n_trades if n_trades > 0 else 0.0
    
    print(f"Total Trades Entered: {n_trades} (Trade execution rate: {n_trades/len(train_df)*100:.1f}%)")
    print(f"Successful Trades (Hit Take-Profit first): {successful_trades}")
    print(f"Failed Trades (Hit Stop-Loss/Time-Limit first): {unsuccessful_trades}")
    print(f"Strategy Win Rate (Precision): {win_rate*100:.2f}%")
    print("==================================================\n")
    
    # ------------------ 2. Future Predictions ------------------
    future_mask = df['USDKRW_Close'].isna()
    future_df = df[future_mask].copy()
    
    print("==================================================")
    print("          Future Predictions (Recently/Future)    ")
    print("==================================================")
    future_cols = ['V16_Predicted_Close', 'Primary_Side', 'Meta_Probability', 'Final_Signal']
    print(future_df[future_cols].to_string())
    print("==================================================\n")
    
    # Save future predictions to CSV
    future_df[future_cols].to_csv('outputs/usdkrw_v16_future_predictions.csv')
    print("Saved future predictions to outputs/usdkrw_v16_future_predictions.csv")
    
    # ------------------ 3. Visualizations ------------------
    df_plot = df[df.index >= '2023-01-01']
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    
    # Upper Panel: Price and Hybrid Prediction
    valid_close = df_plot['USDKRW_Close']
    ax1.plot(df_plot.index, valid_close, label='True USDKRW Close', color='black', linewidth=2.5)
    ax1.plot(df_plot.index, df_plot['V16_Predicted_Close'], label='V16 Hybrid Prediction (Linear+XGBoost)', color='#1f77b4', linestyle='--', linewidth=2)
    
    future_start_date = df[df['USDKRW_Close'].notna()].index.max()
    ax1.axvline(future_start_date, color='red', linestyle=':', label='Future Forecast Horizon Start', alpha=0.8)
    
    ax1.set_title('USDKRW V16 Model: Hybrid Trend-Residual Replication (No F6)', fontsize=14, fontweight='bold')
    ax1.set_ylabel('USDKRW Exchange Rate', fontsize=12)
    ax1.legend(loc='upper left', fontsize=10)
    ax1.grid(True, alpha=0.3)
    
    # Lower Panel: Meta Probability
    ax2.plot(df_plot.index, df_plot['Meta_Probability'] * 100, label='Meta Probability (Success Confidence %)', color='#8c564b', linewidth=1.5)
    ax2.axhline(threshold * 100, color='red', linestyle='--', alpha=0.7, label=f'Threshold ({threshold*100:.0f}%)')
    
    long_mask = (df_plot['Primary_Side'] == 1) & (df_plot['Meta_Probability'] >= threshold)
    short_mask = (df_plot['Primary_Side'] == -1) & (df_plot['Meta_Probability'] >= threshold)
    
    ax2.fill_between(df_plot.index, 0, 100, where=long_mask, color='green', alpha=0.15, label='Strategy Long Signal')
    ax2.fill_between(df_plot.index, 0, 100, where=short_mask, color='red', alpha=0.15, label='Strategy Short Signal')
    
    ax2.axvline(future_start_date, color='red', linestyle=':', alpha=0.8)
    ax2.set_title('Meta Model Confidence Score & Active Signals (Excluding Volatility Feature)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Probability (%)', fontsize=12)
    ax2.set_xlabel('Date', fontsize=12)
    ax2.set_ylim(0, 100)
    ax2.legend(loc='lower left', fontsize=10)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    chart_path = 'outputs/usdkrw_v16_chart.png'
    plt.savefig(chart_path, dpi=300)
    print(f"Saved visualization to {chart_path}")
    
    # Copy to user brain folder
    os.makedirs('/Users/jwlee/.gemini/antigravity/brain/44a8a626-d110-40fa-86c5-ce77c52e23b5/outputs', exist_ok=True)
    os.system('cp outputs/usdkrw_v16_chart.png /Users/jwlee/.gemini/antigravity/brain/44a8a626-d110-40fa-86c5-ce77c52e23b5/outputs/USDKRW_V16_Chart.png')
    print("Copied chart to artifact folder as USDKRW_V16_Chart.png")
    
if __name__ == '__main__':
    main()
