import os
import pandas as pd

def inspect_dirty_rows(filename):
    df = pd.read_csv(filename)
    df['ParsedDate'] = pd.to_datetime(df['Date'], errors='coerce')
    df = df.dropna(subset=['ParsedDate']).sort_values('ParsedDate')
    df['Diff'] = df['ParsedDate'].diff().dt.days
    dirty = df[df['Diff'] < 5]
    print(f"=== {filename} (len={len(df)}) ===")
    for idx, row in dirty.iterrows():
        prev_row = df.loc[idx - 1] if idx - 1 in df.index else None
        print(f"Row {idx}: {row['Date']} (diff={row['Diff']} days from {prev_row['Date'] if prev_row is not None else 'None'})")

inspect_dirty_rows("data/rebuilt/SP500.csv")
inspect_dirty_rows("data/rebuilt/GOLD.csv")
inspect_dirty_rows("data/rebuilt/10YUSB.csv")
inspect_dirty_rows("data/rebuilt/KOSPI.csv")
