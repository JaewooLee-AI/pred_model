import pandas as pd

df = pd.read_csv("data/rebuilt/10YUSB_M1980.csv")
# Find where Date is 2009-06-18 or 2009-06-19
matches = df[df['Date'].isin(['2009-06-12', '2009-06-18', '2009-06-19', '2009-06-26'])]
print(matches)
