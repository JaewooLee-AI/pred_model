import pandas as pd
import numpy as np

# Load V13 inference results
df = pd.read_csv('/Users/jwlee/project/pred_model/SP500/V13_No_F6/outputs/sp500_v12_final_inference.csv')
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)
df = df.dropna(subset=['Final_Signal', 'SP500_Close'])

# Find contiguous blocks of Final_Signal
blocks = []
current_signal = df.iloc[0]['Final_Signal']
start_date = df.iloc[0]['Date']
start_price = df.iloc[0]['SP500_Close']

for i in range(1, len(df)):
    signal = df.iloc[i]['Final_Signal']
    if signal != current_signal or i == len(df) - 1:
        end_date = df.iloc[i-1]['Date'] if signal != current_signal else df.iloc[i]['Date']
        end_price = df.iloc[i-1]['SP500_Close'] if signal != current_signal else df.iloc[i]['SP500_Close']
        
        if start_price > 0:
            ret = (end_price - start_price) / start_price * 100
        else:
            ret = 0.0
            
        duration = (end_date - start_date).days
        
        blocks.append({
            'Start_Date': start_date,
            'End_Date': end_date,
            'Signal': current_signal,
            'Return': ret,
            'Duration_Days': duration
        })
        
        current_signal = signal
        start_date = df.iloc[i]['Date']
        start_price = df.iloc[i]['SP500_Close']

print("Searching for Whipsaw Error Periods (Short duration flips)...\n")

for i in range(len(blocks) - 1):
    b1 = blocks[i]
    b2 = blocks[i+1]
    
    # Just look for short contiguous opposite blocks where it was wrong both times
    if b1['Duration_Days'] < 400 and b2['Duration_Days'] < 400:
        
        # Case A: Bear -> Bull Whipsaw (Wrong both times)
        if b1['Signal'] == 0 and b1['Return'] > 0 and b2['Signal'] == 1 and b2['Return'] < 0:
            print(f"🔥 Bear -> Bull Whipsaw Detected!")
            print(f"  [Period 1] {b1['Start_Date'].strftime('%Y-%m-%d')} to {b1['End_Date'].strftime('%Y-%m-%d')}")
            print(f"     Model: BEAR (0)  |  Market Return: +{b1['Return']:.2f}% (Market went UP)")
            print(f"  [Period 2] {b2['Start_Date'].strftime('%Y-%m-%d')} to {b2['End_Date'].strftime('%Y-%m-%d')}")
            print(f"     Model: BULL (1)  |  Market Return: {b2['Return']:.2f}% (Market went DOWN)")
            
            future_1y = b2['End_Date'] + pd.Timedelta(days=365)
            future_2y = b2['End_Date'] + pd.Timedelta(days=730)
            
            f1y_row = df[(df['Date'] >= future_1y - pd.Timedelta(days=10)) & (df['Date'] <= future_1y + pd.Timedelta(days=10))]
            f2y_row = df[(df['Date'] >= future_2y - pd.Timedelta(days=10)) & (df['Date'] <= future_2y + pd.Timedelta(days=10))]
            
            end_p2_price = df[df['Date'] == b2['End_Date']]['SP500_Close'].values[0]
            
            if len(f1y_row) > 0:
                ret_1y = (f1y_row.iloc[0]['SP500_Close'] - end_p2_price) / end_p2_price * 100
                print(f"  [Outcome] 1 Year Later: {ret_1y:+.2f}%")
            if len(f2y_row) > 0:
                ret_2y = (f2y_row.iloc[0]['SP500_Close'] - end_p2_price) / end_p2_price * 100
                print(f"  [Outcome] 2 Years Later: {ret_2y:+.2f}%")
            print("-" * 50)
            
        # Case B: Bull -> Bear Whipsaw (Wrong both times)
        elif b1['Signal'] == 1 and b1['Return'] < 0 and b2['Signal'] == 0 and b2['Return'] > 0:
            print(f"❄️ Bull -> Bear Whipsaw Detected!")
            print(f"  [Period 1] {b1['Start_Date'].strftime('%Y-%m-%d')} to {b1['End_Date'].strftime('%Y-%m-%d')}")
            print(f"     Model: BULL (1)  |  Market Return: {b1['Return']:.2f}% (Market went DOWN)")
            print(f"  [Period 2] {b2['Start_Date'].strftime('%Y-%m-%d')} to {b2['End_Date'].strftime('%Y-%m-%d')}")
            print(f"     Model: BEAR (0)  |  Market Return: +{b2['Return']:.2f}% (Market went UP)")
            
            future_1y = b2['End_Date'] + pd.Timedelta(days=365)
            future_2y = b2['End_Date'] + pd.Timedelta(days=730)
            
            f1y_row = df[(df['Date'] >= future_1y - pd.Timedelta(days=10)) & (df['Date'] <= future_1y + pd.Timedelta(days=10))]
            f2y_row = df[(df['Date'] >= future_2y - pd.Timedelta(days=10)) & (df['Date'] <= future_2y + pd.Timedelta(days=10))]
            
            end_p2_price = df[df['Date'] == b2['End_Date']]['SP500_Close'].values[0]
            
            if len(f1y_row) > 0:
                ret_1y = (f1y_row.iloc[0]['SP500_Close'] - end_p2_price) / end_p2_price * 100
                print(f"  [Outcome] 1 Year Later: {ret_1y:+.2f}%")
            if len(f2y_row) > 0:
                ret_2y = (f2y_row.iloc[0]['SP500_Close'] - end_p2_price) / end_p2_price * 100
                print(f"  [Outcome] 2 Years Later: {ret_2y:+.2f}%")
            print("-" * 50)
