import pandas as pd
df = pd.read_csv('datasets/^spx_d_1980.csv', index_col=0, parse_dates=True)
print("Describe VOL_4_Close:")
print(df['VOL_4_Close'].describe())
print("\nSample from 2000-01:")
print(df[['Close', 'VOL_4_Close']].loc['2000-01-03':'2000-01-20'])
