import pandas as pd
import numpy as np

# Load V13 inference results
df = pd.read_csv('/Users/jwlee/project/pred_model/SP500/V13_No_F6/outputs/sp500_v12_final_inference.csv')
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

# Period: 2026-06-01 to 2027-06-01
period = df[(df['Date'] >= '2026-06-01') & (df['Date'] <= '2027-06-01')].copy()

if not period.empty:
    print("==== Future Prediction: 2026-06-01 to 2027-06-01 ====")
    print(period[['Date', 'SP500_Close', 'Final_Signal', 'Engine_Score']].to_string(index=False))
    
    max_price = period['SP500_Close'].max()
    min_price = period['SP500_Close'].min()
    volatility = (max_price - min_price) / min_price * 100
    print(f"\nMax Price: {max_price:.2f}")
    print(f"Min Price: {min_price:.2f}")
    print(f"Volatility (Peak-to-Trough Range): {volatility:.2f}%")
else:
    print("No data found for this period.")
