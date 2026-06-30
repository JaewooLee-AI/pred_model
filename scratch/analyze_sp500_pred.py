import pandas as pd
import numpy as np

def align_to_friday(date_series):
    diff = date_series.dt.weekday - 4
    diff = np.where(diff > 3, diff - 7, diff)
    diff = np.where(diff < -3, diff + 7, diff)
    return date_series - pd.to_timedelta(diff, unit='D')

def main():
    # Load SP500_PRED.csv
    pred_df = pd.read_csv('SP500/SP500_PRED.csv')
    pred_df['Date'] = pd.to_datetime(pred_df['Date'].astype(str).str.replace('.', '-'))
    pred_df = pred_df.rename(columns={'Close': 'External_PRED'})
    
    # Clean and group by Friday
    pred_df['Date'] = align_to_friday(pred_df['Date'])
    pred_df = pred_df.groupby('Date')['External_PRED'].mean().reset_index()
    
    # Load our V16 predictions
    v16_df = pd.read_csv('SP500/V16_Strict_OOS/outputs/sp500_v16_final.csv')
    v16_df['Date'] = pd.to_datetime(v16_df['Date'])
    v16_df['Date'] = align_to_friday(v16_df['Date'])
    v16_df = v16_df.groupby('Date').first().reset_index()
    
    # Merge on Date
    merged = pd.merge(v16_df, pred_df, on='Date', how='inner')
    
    print(f"Merged Length: {len(merged)} weeks")
    print(f"Date range: {merged['Date'].min().strftime('%Y-%m-%d')} to {merged['Date'].max().strftime('%Y-%m-%d')}")
    
    # Correlation between V16 predicted price and External_PRED
    # We only look at non-NaN close values (historical section)
    hist_df = merged[merged['SP500_Close'].notna()]
    if len(hist_df) > 0:
        corr_hist = hist_df['V16_Predicted_Close'].corr(hist_df['External_PRED'])
        print(f"Historical Correlation (V16 Pred vs External PRED): {corr_hist:.4f}")
    else:
        print("No historical rows found.")
        
    # Correlation in future section
    fut_df = merged[merged['SP500_Close'].isna()]
    if len(fut_df) > 0:
        corr_fut = fut_df['V16_Predicted_Close'].corr(fut_df['External_PRED'])
        print(f"Future Correlation (V16 Pred vs External PRED): {corr_fut:.4f}")
    else:
        print("No future rows found.")
        
    # Let's see what happens if we normalize them and print head/tail
    print("\nRecent 10 weeks comparison:")
    cols = ['Date', 'SP500_Close', 'V16_Predicted_Close', 'External_PRED']
    print(merged[cols].tail(10))

if __name__ == '__main__':
    main()
