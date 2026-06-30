import pandas as pd
import numpy as np

def main():
    df = pd.read_csv('../scratch/v16_aggregated_macro.csv')
    df['Date'] = pd.to_datetime(df['Date'])
    df = df.sort_values('Date').reset_index(drop=True)
    
    # Fill NaNs for matching
    df_filled = df.ffill().bfill()
    
    # Calculate correlations of probabilities
    prob_cols = [c for c in df_filled.columns if c.endswith('_Prob')]
    sig_cols = [c for c in df_filled.columns if c.endswith('_Sig')]
    
    prob_corr = df_filled[prob_cols].corr()
    print("=== Correlation Matrix of Predicted Meta Probabilities ===")
    print(prob_corr.round(2))
    print("\n")
    
    # Check for specific economic contradictions
    print("=== Analyzing Logical/Economic Contradictions in Future Predictions ===")
    
    contradictions = []
    
    for idx, row in df_filled.iterrows():
        date_str = row['Date'].strftime('%Y-%m-%d')
        
        # 1. DX (Dollar Index) vs USDEUR (USD/EUR)
        # Dollar Index rises -> USD/EUR exchange rate (USD per 1 EUR? No, USDEUR is USD per EUR? 
        # Wait, if USDEUR is exchange rate of EUR in USD, e.g. 1.08, then USD strengthening means USDEUR drops.
        # Let's check the base value: USDEUR is ~0.86, which is Euro in terms of Dollar, or Dollar in terms of Euro?
        # 1 USD = 0.92 EUR. So USDEUR = 0.86 means USD per EUR is ~1.08? Or EUR per USD is ~0.92?
        # Let's check: USDEUR close was 0.86. So it is EUR per USD. (Euro price of 1 Dollar, e.g. 0.90 EUR per USD).
        # Yes, if USD strengthens, USDEUR (EUR per USD) rises.
        # So DX_Sig and USDEUR_Sig should be positively correlated.
        if row['DX_Sig'] * row['USDEUR_Sig'] < 0:
            contradictions.append({
                'Date': date_str,
                'Type': 'DX vs USDEUR Contradiction',
                'Details': f"DX Sig = {row['DX_Sig']}, USDEUR Sig = {row['USDEUR_Sig']} (Opposite directions for USD index and USD/EUR)"
            })
            
        # 2. Risk-Off Consistency: SP500/NASDAQ vs USDJPY & USDKRW
        # If USDJPY drops (Yen strengthens / Carry liquidation) and Stocks drop, USDKRW (Dollar-Won) should rise (Won weakens).
        # Contradiction: If Stocks drop, Yen strengthens (USDJPY falls), but USDKRW also drops (Won strengthens? In risk-off, Won should weaken, i.e., USDKRW rise).
        if row['SP500_Sig'] == -1 and row['NASDAQ_Sig'] == -1 and row['USDJPY_Sig'] == -1 and row['USDKRW_Sig'] == -1:
            contradictions.append({
                'Date': date_str,
                'Type': 'Risk-Off Currency Mismatch',
                'Details': f"Stocks drop & Yen strengthens (Carry unwinding), but USDKRW drops (Won strengthens? Unlikely in risk-off)"
            })
            
        # 3. Gold vs Dollar Index (DX)
        # Gold is denominated in USD. DX rises -> Gold should fall.
        # Strong contradiction: DX Sig = 1 (strong dollar) and GOLD Sig = 1 (strong gold) with high probabilities
        if row['DX_Sig'] == 1 and row['GOLD_Sig'] == 1 and row['DX_Prob'] > 0.45 and row['GOLD_Prob'] > 0.45:
            contradictions.append({
                'Date': date_str,
                'Type': 'Gold & USD Dual Strength',
                'Details': f"Both DX and GOLD have buy signals (DX_Prob={row['DX_Prob']:.2f}, GOLD_Prob={row['GOLD_Prob']:.2f}). Denominator effect ignored."
            })
            
        # 4. Bond Yields (10YUSB) vs Stocks (SP500/NASDAQ)
        # In a severe stock crash (Sig -1), yields typically drop (yield Sig -1) due to flight to safety.
        # If yields rise (yield Sig 1) while stocks crash (Sig -1), it indicates a stagflationary bond-selloff.
        # If yields drop (yield Sig -1) while stocks rise (Sig 1), it's a goldilocks scenario.
        # Let's note when we have yields rising (yield Sig 1) and stocks crashing (Sig -1) to see if it makes sense with WTI.
        if row['SP500_Sig'] == -1 and row['10YUSB_Sig'] == 1 and row['WTI_Sig'] != 1:
            contradictions.append({
                'Date': date_str,
                'Type': 'Yield Rise in Stock Crash without Oil Spike',
                'Details': f"Stocks crash and Yields rise, but WTI is not signaling long (WTI_Sig={row['WTI_Sig']}). Lack of stagflation trigger."
            })
            
    # Display contradictions
    contra_df = pd.DataFrame(contradictions)
    if not contra_df.empty:
        print(f"Total logical mismatches found: {len(contra_df)}")
        print(contra_df.to_string(index=False))
    else:
        print("No severe contradictions found in the rules.")

if __name__ == '__main__':
    main()
