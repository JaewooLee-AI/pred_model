import pandas as pd
import matplotlib.pyplot as plt
import os

def main():
    df = pd.read_csv('outputs/sp500_v15_final.csv', index_col='Date', parse_dates=True)
    
    # Plot recent history & future (e.g. from 2023 onwards)
    df_plot = df[df.index >= '2023-01-01']
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12), gridspec_kw={'height_ratios': [3, 1]}, sharex=True)
    
    # Upper Panel: Price and Hybrid Prediction
    ax1.plot(df_plot.index, df_plot['SP500_Close'], label='True SP500 Close', color='black', linewidth=2)
    
    # Plot V15 Hybrid Predicted Close (shifted back by 12 weeks to align visually with target)
    # Plot V15 Hybrid Predicted Close directly (it extends into the future because features exist)
    ax1.plot(df_plot.index, df_plot['V15_Predicted_Close'], label='V15 Hybrid Prediction', color='blue', linestyle='--', linewidth=2)
    
    ax1.set_title('S&P 500 V15 Experimental: Hybrid Trend-Residual Extrapolation')
    ax1.set_ylabel('S&P 500 Price')
    # Lower Panel: Meta Probability
    ax2.plot(df_plot.index, df_plot['Meta_Probability'] * 100, label='Meta Probability (Success Rate %)', color='purple', linewidth=1.5)
    ax2.axhline(50, color='red', linestyle='--', alpha=0.5, label='50% Threshold')
    
    # Highlight high probability long areas
    ax2.fill_between(df_plot.index, 0, df_plot['Meta_Probability'] * 100, where=(df_plot['Primary_Side'] == 1) & (df_plot['Meta_Probability'] > 0.5), color='green', alpha=0.2, label='High Prob Long')
    ax2.fill_between(df_plot.index, 0, df_plot['Meta_Probability'] * 100, where=(df_plot['Primary_Side'] == -1) & (df_plot['Meta_Probability'] > 0.5), color='red', alpha=0.2, label='High Prob Short')
    
    ax2.set_title('Meta Model Confidence Score (Using F6 & VOL4_F6)')
    ax2.set_ylabel('Probability (%)')
    ax2.set_xlabel('Date')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('outputs/sp500_v15_chart.png')
    
    # Copy to user directory
    os.system('cp outputs/sp500_v15_chart.png /Users/jwlee/.gemini/antigravity/brain/44a8a626-d110-40fa-86c5-ce77c52e23b5/SP500_V15_Chart.png')
    print("Charting complete. Saved to SP500_V15_Chart.png")

if __name__ == '__main__':
    main()
