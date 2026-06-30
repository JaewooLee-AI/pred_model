import pandas as pd
import numpy as np

# Load SP500 and KOSPI consolidated files
sp500 = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)
kospi = pd.read_csv('docs/KOSPI_M1980.csv', index_col='Date', parse_dates=True)

# Merge on Date
merged = sp500.join(kospi.drop(columns=['KOSPI_Close'], errors='ignore'), how='inner')
merged = merged.sort_index()

# Select the prediction period: June 2026 to October 2026
start_date = '2026-06-01'
end_date = '2026-10-31'
period_df = merged.loc[start_date:end_date]

print("Comparison of SP500 and KOSPI predictions (June 2026 - October 2026):")
print("-" * 80)
print(f"{'Date':<12} | {'SP500_F12':<10} | {'KOSPI_F12':<10} | {'SP500_F24':<10} | {'KOSPI_F24':<10}")
print("-" * 80)
for idx, row in period_df.iterrows():
    print(f"{idx.strftime('%Y-%m-%d'):<12} | {row['SP500_M1980_F12']:<10.0f} | {row['KOSPI_M1980_F12']:<10.0f} | {row['SP500_M1980_F24']:<10.0f} | {row['KOSPI_M1980_F24']:<10.0f}")

# Calculate historical rolling correlation between SP500 and KOSPI F12 predictions
merged['F12_Corr'] = merged['SP500_M1980_F12'].rolling(52).corr(merged['KOSPI_M1980_F12'])
merged['F24_Corr'] = merged['SP500_M1980_F24'].rolling(52).corr(merged['KOSPI_M1980_F24'])

print("\nHistorical Rolling Correlation (52-week rolling window) between SP500 and KOSPI Predictions:")
print("-" * 80)
print(merged[['F12_Corr', 'F24_Corr']].describe())

# Check percentage of times they decouple (correlation is negative)
neg_corr_f12 = (merged['F12_Corr'] < 0).mean()
neg_corr_f24 = (merged['F24_Corr'] < 0).mean()
print(f"\nPercentage of time SP500 and KOSPI F12 predictions DECOUPLE (Negative Correlation): {neg_corr_f12:.2%}")
print(f"Percentage of time SP500 and KOSPI F24 predictions DECOUPLE (Negative Correlation): {neg_corr_f24:.2%}")
