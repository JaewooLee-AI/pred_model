import pandas as pd

df = pd.read_csv('output/NASDAQ.csv', index_col=0, parse_dates=True)

# 1. 1995-11-29 이전 데이터 삭제
df = df[df.index > pd.to_datetime('1995-11-29')]

# 2. NASDAQ_VOL_12 컬럼 삭제
if 'NASDAQ_VOL_12' in df.columns:
    df.drop(columns=['NASDAQ_VOL_12'], inplace=True)

# 3. 잘못된 VOL4 컬럼명 수정 (NASDAQ_VOL4_M1980_F6 -> NASDAQ_M1980_VOL4_F6)
rename_dict = {}
for col in df.columns:
    if 'VOL4_M' in col:
        # e.g., NASDAQ_VOL4_M1980_F6 -> NASDAQ_M1980_VOL4_F6
        parts = col.split('_')
        if len(parts) == 4 and parts[1] == 'VOL4' and parts[2].startswith('M') and parts[3].startswith('F'):
            new_name = f"{parts[0]}_{parts[2]}_{parts[1]}_{parts[3]}"
            rename_dict[col] = new_name

if rename_dict:
    df.rename(columns=rename_dict, inplace=True)

df.to_csv('output/NASDAQ.csv')
print(f"Cleanup completed. Remaining rows: {len(df)}")
