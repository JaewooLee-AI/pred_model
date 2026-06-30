import os
import pandas as pd

rebuilt_dir = "data/rebuilt"
for f in sorted(os.listdir(rebuilt_dir)):
    if f.endswith(".csv") and not f.endswith("Forecast.csv") and "Forecast" not in f and "Daily" not in f and "Backtest" not in f and "Expanded" not in f:
        path = os.path.join(rebuilt_dir, f)
        try:
            df = pd.read_csv(path)
            if 'Date' in df.columns:
                df['ParsedDate'] = pd.to_datetime(df['Date'], errors='coerce')
                df = df.dropna(subset=['ParsedDate']).sort_values('ParsedDate')
                diffs = df['ParsedDate'].diff().dt.days
                daily_rows = (diffs < 5).sum()
                if daily_rows > 0:
                    print(f"[DIRTY] {f:<20} | len: {len(df):<5} | has {daily_rows} rows with diff < 5 days (daily pollution)")
                else:
                    print(f"[CLEAN] {f:<20} | len: {len(df):<5} | all weekly")
        except Exception as e:
            print(f"Error checking {f}: {e}")
