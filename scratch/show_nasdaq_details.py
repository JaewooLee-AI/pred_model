import pandas as pd

def show_csv_details(name):
    df = pd.read_csv(name)
    print(f"=== {name} ===")
    print(f"Columns: {list(df.columns)}")
    print(f"Shape: {df.shape}")
    print("Head (first 5 rows):")
    print(df[['Date'] + [c for c in df.columns if c != 'Date'][:3]].head(5))
    print("Tail (last 5 rows):")
    print(df[['Date'] + [c for c in df.columns if c != 'Date'][:3]].tail(5))

show_csv_details("data/rebuilt/NASDAQ.csv")
print()
show_csv_details("data/rebuilt/NASDAQ_rebuilt_dtw.csv")
