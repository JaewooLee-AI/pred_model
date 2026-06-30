import pandas as pd
df = pd.read_csv('/Users/jwlee/project/pred_model/V3/models/SP500_rebuilt_50rep.csv')

def check_col(col):
    if col in df.columns:
        return df[col].notna().sum()
    return 0

print(f"Total Rows in CSV: {len(df)}")
print(f"M1980_F6 Completed: {check_col('SP500_M1980_F6')}")
print(f"M2000_F6 Completed: {check_col('SP500_M2000_F6')}")
print(f"VOL4_F6 Completed: {check_col('SP500_M1980_VOL4_F6')}")
