import pandas as pd

df = pd.read_csv("data/rebuilt/SP500.csv")
row = df[df['Date'] == '2026-02-13']
print("=== Values in SP500.csv for 2026-02-13 ===")
print(row)

# Let's check in the other files if they exist
for f in ["SP500_rebuilt_50rep.csv", "SP500_test_F12.csv", "SP500_M1980.csv", "SP500_M2000.csv"]:
    try:
        tmp = pd.read_csv(f"data/rebuilt/{f}")
        r = tmp[tmp['Date'] == '2026-02-13']
        if not r.empty:
            print(f"\n=== Values in {f} ===")
            print(r)
    except Exception as e:
        pass
