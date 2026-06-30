import pandas as pd

df1980 = pd.read_csv("data/raw/10yusy_b_d_1980.csv", index_col=0, parse_dates=True)
df2000 = pd.read_csv("data/raw/10yusy_b_d_2000.csv", index_col=0, parse_dates=True)

print("df1980 date range 2009-06-15 to 2009-06-21:")
print(df1980.loc['2009-06-15':'2009-06-21'])

print("\ndf2000 date range 2009-06-15 to 2009-06-21:")
print(df2000.loc['2009-06-15':'2009-06-21'])
