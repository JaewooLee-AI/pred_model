import pandas as pd
import numpy as np
import os

def main():
    df = pd.read_csv('outputs/unified_macro_predictions.csv', index_col='Date', parse_dates=True)
    
    # Load original master sheet to get actual Close columns for risk-off evaluation
    master_df = pd.read_csv('outputs/master_macro_sheet.csv', index_col='Date', parse_dates=True)
    df = df.join(master_df[[c for c in master_df.columns if c.endswith('_Close') or c.endswith('_Rolling_Vol_20')]])
    
    # Select future dates (from 2026-05-29 onwards)
    future_df = df[df.index >= '2026-05-29']
    
    # Calculate correlation matrix of predicted probabilities
    prob_cols = [c for c in future_df.columns if c.endswith('_Meta_Probability_pred')]
    sig_cols = [c for c in future_df.columns if c.endswith('_Final_Signal_pred')]
    
    prob_corr = future_df[prob_cols].corr()
    sig_corr = future_df[sig_cols].corr()
    
    # Clean up names for printout
    clean_names = {c: c.replace('_Meta_Probability_pred', '') for c in prob_cols}
    prob_corr = prob_corr.rename(columns=clean_names, index=clean_names)
    sig_corr = sig_corr.rename(columns={c: c.replace('_Final_Signal_pred', '') for c in sig_cols}, index={c: c.replace('_Final_Signal_pred', '') for c in sig_cols})
    
    print("==========================================================")
    print("      V17 Unified Cross-Asset Macro Model Correlations   ")
    print("==========================================================")
    print("\nCorrelation Matrix of Predicted Probabilities (Future Horizon):")
    print(prob_corr.round(2))
    
    print("\nCorrelation Matrix of Trading Signals (Future Horizon):")
    print(sig_corr.round(2))
    
    print("\nChecking for Foreign Exchange & Macro Mismatches...")
    mismatches = 0
    for date, row in future_df.iterrows():
        date_str = date.strftime('%Y-%m-%d')
        
        # 1. DX vs USDEUR
        dx_sig = row['DX_Final_Signal_pred']
        usdeur_sig = row['USDEUR_Final_Signal_pred']
        if dx_sig * usdeur_sig < 0:
            print(f"[{date_str}] DX vs USDEUR mismatch: DX_Sig={dx_sig}, USDEUR_Sig={usdeur_sig}")
            mismatches += 1
            
        # 2. Risk-Off Consistency
        sp500_sig = row['SP500_Final_Signal_pred']
        nasdaq_sig = row['NASDAQ_Final_Signal_pred']
        usdjpy_sig = row['USDJPY_Final_Signal_pred']
        usdkrw_sig = row['USDKRW_Final_Signal_pred']
        if sp500_sig == -1 and nasdaq_sig == -1 and usdjpy_sig == -1 and usdkrw_sig == -1:
            print(f"[{date_str}] Risk-off Mismatch: Stocks & JPY strengthen, but KRW also strengthens (USDKRW=-1)")
            mismatches += 1
            
    print(f"\nTotal logical mismatches found: {mismatches}")
    
    # Save a clean aggregate table of signals
    clean_cols = {}
    for col in sig_cols:
        clean_cols[col] = col.replace('_Final_Signal_pred', '_Sig')
    for col in prob_cols:
        clean_cols[col] = col.replace('_Meta_Probability_pred', '_Prob')
        
    out_df = future_df[sig_cols + prob_cols].rename(columns=clean_cols)
    out_df = out_df.sort_index()
    
    out_path = 'outputs/unified_macro_aggregated_future.csv'
    out_df.to_csv(out_path)
    print(f"\nSaved aggregated future predictions to {out_path}")
    print(out_df.head(20).to_string())

if __name__ == '__main__':
    main()
