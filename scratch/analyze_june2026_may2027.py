import pandas as pd
import numpy as np

# Load the consolidated SP500 file
df = pd.read_csv('output/SP500.csv', index_col='Date', parse_dates=True)

# Select the period: June 2026 to May 2027
start_date = '2026-06-01'
end_date = '2027-05-31'
period_df = df.loc[start_date:end_date]

print("Period Data:")
print(period_df.to_string())

print("\n--- Statistics for M1980 Features in this period ---")
print(period_df[['SP500_M1980_F6', 'SP500_M1980_F12', 'SP500_M1980_F24']].describe())

# Check how many weeks have high scores
print("\nM1980 F6 Score Distribution:")
print(pd.cut(period_df['SP500_M1980_F6'], bins=[-1, 20, 50, 80, 101], labels=['Very Low (0-20)', 'Low (21-50)', 'High (51-80)', 'Very High (81-100)']).value_counts().sort_index())

print("\nM1980 F12 Score Distribution:")
print(pd.cut(period_df['SP500_M1980_F12'], bins=[-1, 20, 50, 80, 101], labels=['Very Low (0-20)', 'Low (21-50)', 'High (51-80)', 'Very High (81-100)']).value_counts().sort_index())

print("\nM1980 F24 Score Distribution:")
print(pd.cut(period_df['SP500_M1980_F24'], bins=[-1, 20, 50, 80, 101], labels=['Very Low (0-20)', 'Low (21-50)', 'High (51-80)', 'Very High (81-100)']).value_counts().sort_index())
