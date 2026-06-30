import pandas as pd

df = pd.read_csv("data/rebuilt/10YUSB_M2000.csv")
matches = df[df['Date'].isin(['2009-06-12', '2009-06-18', '2009-06-19', '2009-06-26'])]
print(matches)
