import pandas as pd
df = pd.read_csv('../outputs/SP500_V5_Features.csv')
print(df[['SP500_M1980_F12_Frac', 'SP500_M1980_F24_Frac', 'SP500_M1980_VOL4_F6_Frac']].iloc[355:555].isna().sum())
