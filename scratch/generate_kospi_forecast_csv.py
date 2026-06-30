import pandas as pd

def main():
    print("Generating KOSPI Forecast CSV...")
    
    # Load M1980 data
    m1980 = pd.read_csv('docs/KOSPI_M1980.csv', index_col='Date', parse_dates=True)
    
    # Filter only future dates where KOSPI_Close is NaN
    # In pandas, if the CSV has empty string or nothing, it becomes NaN
    forecast_df = m1980[m1980['KOSPI_Close'].isna()].copy()
    
    # Calculate Ensemble_Avg (F12 and F24 only)
    forecast_df['Ensemble_Avg'] = forecast_df[['KOSPI_M1980_F12', 'KOSPI_M1980_F24']].mean(axis=1)
    
    # Select columns to match SP500 style
    # Since F6 is missing, we just include F12, F24, and Ensemble_Avg
    forecast_df = forecast_df[['KOSPI_M1980_F12', 'KOSPI_M1980_F24', 'Ensemble_Avg']]
    
    # Save to CSV
    out_path = 'output/KOSPI_Ensemble_Forecast.csv'
    forecast_df.to_csv(out_path)
    
    print(f"Successfully saved to {out_path}")
    print(forecast_df.head())

if __name__ == '__main__':
    main()
