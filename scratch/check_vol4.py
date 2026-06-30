import pandas as pd
df = pd.read_csv('/Users/jwlee/project/pred_model/V3/models/SP500_rebuilt_50rep.csv')
print(f"Total target dates: 1588")
print(f"Completed VOL4 rows: {df['SP500_M1980_VOL4_F6'].notna().sum()}")
