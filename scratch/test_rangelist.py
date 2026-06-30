import pandas as pd
from datetime import datetime

def test_rangelist(filename, from_dt, to_dt):
    data = pd.read_csv(filename, index_col=0, parse_dates=True)
    dateFormatter = "%Y-%m-%d"
    from_date = datetime.strptime(from_dt, dateFormatter)
    to_date = datetime.strptime(to_dt, dateFormatter)

    print(f"File: {filename}")
    print(f"Index range in file: {data.index.min()} to {data.index.max()}")
    print(f"Is to_date ({to_dt}) in index? {to_date in data.index}")
    print(f"Last few dates in file:")
    print(data.index[-5:])

    # Original logic
    i = 0
    start = 0
    end = 0
    for d in data.index:
        if d >= from_date:
            start = i
            break
        i += 1

    i = 0
    for d in data.index:
        if d >= to_date:
            end = i
            break
        i += 1

    sliced = data[start:end+1]
    print(f"Original logic: start={start}, end={end}, slice length={len(sliced)}")
    if len(sliced) > 0:
        print(f"Slice index range: {sliced.index.min()} to {sliced.index.max()}")
    else:
        print("Slice is EMPTY!")

print("=== SPX M1980 ===")
test_rangelist("data/raw/^spx_d_1980.csv", "2026-06-12", "2026-06-19")

print("\n=== SPX M2000 ===")
test_rangelist("data/raw/^spx_d_2000.csv", "2026-06-12", "2026-06-19")
