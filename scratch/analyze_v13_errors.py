import pandas as pd
import numpy as np

# Load V13 inference results
df = pd.read_csv('/Users/jwlee/project/pred_model/SP500/V13_No_F6/outputs/sp500_v12_final_inference.csv')
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values('Date').reset_index(drop=True)

# Primary_Target: 1 (Bull), 0 (Bear), 2 (Sideways)
# Final_Signal: 1 (Bull), 0 (Bear)
# We only care about instances where Primary_Target is not NaN.
eval_df = df.dropna(subset=['Primary_Target', 'Final_Signal', 'SP500_Close']).copy()

# False Positive (FP): Model predicted Bull (1), but actual was Bear (0)
# False Negative (FN): Model predicted Bear (0), but actual was Bull (1)

fp_cases = eval_df[(eval_df['Final_Signal'] == 1) & (eval_df['Primary_Target'] == 0)].copy()
fn_cases = eval_df[(eval_df['Final_Signal'] == 0) & (eval_df['Primary_Target'] == 1)].copy()

print(f"Total Valid Predictions: {len(eval_df)}")
print(f"Total False Positives (Predicted Bull, Actual Bear): {len(fp_cases)}")
print(f"Total False Negatives (Predicted Bear, Actual Bull): {len(fn_cases)}")

# Function to get future price N weeks from a given date
def get_future_price(date, weeks):
    future_date = date + pd.Timedelta(weeks=weeks)
    # Find the closest date within 10 days
    future_row = df[(df['Date'] >= future_date - pd.Timedelta(days=10)) & 
                    (df['Date'] <= future_date + pd.Timedelta(days=10))]
    if len(future_row) > 0:
        return future_row.iloc[0]['SP500_Close']
    return np.nan

# Analyze False Positives
print("\n--- False Positives Analysis (Model predicted UP, but market went DOWN in Year 1) ---")
fp_results = []
for idx, row in fp_cases.iterrows():
    date = row['Date']
    price_0 = row['SP500_Close']
    price_1y = get_future_price(date, 50)
    price_2y = get_future_price(date, 100)
    
    if pd.notna(price_1y) and pd.notna(price_2y):
        ret_1y = (price_1y - price_0) / price_0 * 100
        ret_2y_from_1y = (price_2y - price_1y) / price_1y * 100
        ret_2y_total = (price_2y - price_0) / price_0 * 100
        
        fp_results.append({
            'Date': date.strftime('%Y-%m-%d'),
            'Year 1 Return': ret_1y,
            'Year 2 Return (From Year 1)': ret_2y_from_1y,
            'Total 2-Year Return': ret_2y_total
        })

fp_res_df = pd.DataFrame(fp_results)
if len(fp_res_df) > 0:
    print(f"Number of FP cases with 2-year history: {len(fp_res_df)}")
    print(f"Average Year 1 Return (The 'Error'): {fp_res_df['Year 1 Return'].mean():.2f}%")
    print(f"Average Year 2 Return (The 'Rebound'): {fp_res_df['Year 2 Return (From Year 1)'].mean():.2f}%")
    print(f"Average Total 2-Year Return: {fp_res_df['Total 2-Year Return'].mean():.2f}%")
    
    rebounded = len(fp_res_df[fp_res_df['Total 2-Year Return'] > 0])
    print(f"Percentage of FP cases that eventually turned profitable in 2 years: {rebounded / len(fp_res_df) * 100:.2f}%\n")

# Analyze False Negatives
print("\n--- False Negatives Analysis (Model predicted DOWN, but market went UP in Year 1) ---")
fn_results = []
for idx, row in fn_cases.iterrows():
    date = row['Date']
    price_0 = row['SP500_Close']
    price_1y = get_future_price(date, 50)
    price_2y = get_future_price(date, 100)
    
    if pd.notna(price_1y) and pd.notna(price_2y):
        ret_1y = (price_1y - price_0) / price_0 * 100
        ret_2y_from_1y = (price_2y - price_1y) / price_1y * 100
        ret_2y_total = (price_2y - price_0) / price_0 * 100
        
        fn_results.append({
            'Date': date.strftime('%Y-%m-%d'),
            'Year 1 Return': ret_1y,
            'Year 2 Return (From Year 1)': ret_2y_from_1y,
            'Total 2-Year Return': ret_2y_total
        })

fn_res_df = pd.DataFrame(fn_results)
if len(fn_res_df) > 0:
    print(f"Number of FN cases with 2-year history: {len(fn_res_df)}")
    print(f"Average Year 1 Return (The 'Error'): {fn_res_df['Year 1 Return'].mean():.2f}%")
    print(f"Average Year 2 Return (The 'Crash'): {fn_res_df['Year 2 Return (From Year 1)'].mean():.2f}%")
    print(f"Average Total 2-Year Return: {fn_res_df['Total 2-Year Return'].mean():.2f}%")
    
    crashed = len(fn_res_df[fn_res_df['Total 2-Year Return'] < 0])
    print(f"Percentage of FN cases that eventually crashed below 0% in 2 years: {crashed / len(fn_res_df) * 100:.2f}%\n")

