import pandas as pd
import numpy as np

# Just check the CSV that WAS saved!
out_df = pd.read_csv('../outputs/SP500_V5_Initial_Ensemble.csv')
print("out_df min date:", out_df['Date'].min())
print(out_df[out_df['Date'] < '2006-01-01'])
