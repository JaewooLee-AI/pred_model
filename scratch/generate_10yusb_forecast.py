import pandas as pd

def generate_forecast_csv():
    df = pd.read_csv('output/10YUSB.csv', index_col='Date', parse_dates=True)
    df = df.sort_index()
    
    future_df = df.loc['2026-06-01':].copy()
    
    out_df = pd.DataFrame(index=future_df.index)
    
    # M2000 Columns (Conservative, sees downtrend in Spring 2027)
    out_df['M2000_F6'] = future_df['10YUSB_M2000_F6']
    out_df['M2000_F12'] = future_df['10YUSB_M2000_F12']
    out_df['M2000_F24'] = future_df['10YUSB_M2000_F24']
    
    # M1980 Columns (Aggressive, sees explosive uptrend in Spring 2027)
    out_df['M1980_F6'] = future_df['10YUSB_M1980_F6']
    out_df['M1980_F12'] = future_df['10YUSB_M1980_F12']
    out_df['M1980_F24'] = future_df['10YUSB_M1980_F24']
    
    # Integrated perspective (Simple average of M1980 and M2000 F6/F12)
    out_df['Integrated_F6'] = (out_df['M1980_F6'] + out_df['M2000_F6']) / 2.0
    out_df['Integrated_F12'] = (out_df['M1980_F12'] + out_df['M2000_F12']) / 2.0
    
    out_df = out_df.dropna(how='all')
    
    output_path = 'output/10YUSB_Forecast_Integrated.csv'
    out_df.to_csv(output_path)
    print(f"Successfully generated {output_path}")

if __name__ == "__main__":
    generate_forecast_csv()
