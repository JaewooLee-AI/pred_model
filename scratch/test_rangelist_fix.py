import pandas as pd
from datetime import datetime

def rangelist_fixed(filename, from_dt, to_dt):
    data = pd.read_csv(filename, index_col=0, parse_dates=True)
    dateFormatter = "%Y-%m-%d"
    from_date = datetime.strptime(from_dt, dateFormatter)
    to_date = datetime.strptime(to_dt, dateFormatter)

    if from_date > data.index[-1]:
        return data.iloc[0:0]

    start = 0
    for i, d in enumerate(data.index):
        if d >= from_date:
            start = i
            break

    end = len(data) - 1
    for i, d in enumerate(data.index):
        if d >= to_date:
            end = i
            break

    return data[start:end+1]

print("=== Fixed SPX M1980 ===")
df = rangelist_fixed("data/raw/^spx_d_1980.csv", "2026-06-12", "2026-06-19")
print(f"Slice length: {len(df)}")
if len(df) > 0:
    print(f"Slice index range: {df.index.min()} to {df.index.max()}")
    print("Dates in slice:")
    print(df.index.tolist())
