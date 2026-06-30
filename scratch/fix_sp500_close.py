import pandas as pd
import numpy as np
import os

base_dir = "/Users/jwlee/project/pred_model"
raw_path = os.path.join(base_dir, "data", "raw", "^spx_d.csv")
rebuilt_path = os.path.join(base_dir, "data", "rebuilt", "SP500.csv")

# 1. Load raw daily data
print("Loading daily raw data...")
df_raw = pd.read_csv(raw_path)
df_raw['ParsedDate'] = pd.to_datetime(df_raw['Date'], errors='coerce')
df_raw = df_raw.set_index('ParsedDate').sort_index()
df_raw = df_raw[df_raw.index.notna()]

# Find the last valid date in raw daily data (where Close is not null)
raw_hist = df_raw[df_raw['Close'].notna()]
last_actual_date = raw_hist.index.max()
print(f"Last actual date in raw daily database: {last_actual_date.strftime('%Y-%m-%d')} (Price: {raw_hist.loc[last_actual_date, 'Close']})")

# 2. Create a fully daily ffilled Close price series for lookup
# This will handle holidays or weekends on weekly dates
df_raw_ffill = df_raw[['Close']].ffill()

# 3. Load rebuilt weekly data
print("\nLoading weekly rebuilt data...")
df_rebuilt = pd.read_csv(rebuilt_path)
df_rebuilt['ParsedDate'] = pd.to_datetime(df_rebuilt['Date'], errors='coerce')
df_rebuilt = df_rebuilt.set_index('ParsedDate').sort_index()
df_rebuilt = df_rebuilt[df_rebuilt.index.notna()]

print(f"Weekly database index range: {df_rebuilt.index.min().strftime('%Y-%m-%d')} to {df_rebuilt.index.max().strftime('%Y-%m-%d')}")
print(f"Total rows in weekly database: {len(df_rebuilt)}")

# Store original non-null count for comparison
original_null_count = df_rebuilt['SP500_Close'].isna().sum()

# 4. Fill values based on date boundary
for date_idx in df_rebuilt.index:
    if date_idx <= last_actual_date:
        # It's in the past (historical period)
        # Look up in the daily ffilled series
        if date_idx in df_raw_ffill.index:
            price = df_raw_ffill.loc[date_idx, 'Close']
        else:
            # If the weekly date falls on a weekend/holiday not in daily index,
            # we use the closest preceding daily price (as of that date)
            preceding_prices = df_raw_ffill.loc[:date_idx]
            if len(preceding_prices) > 0:
                price = preceding_prices.iloc[-1]['Close']
            else:
                price = np.nan
        
        df_rebuilt.loc[date_idx, 'SP500_Close'] = price
    else:
        # It's in the future period
        df_rebuilt.loc[date_idx, 'SP500_Close'] = np.nan

# 5. Verification
print("\n--- VERIFICATION ---")
past_df = df_rebuilt[df_rebuilt.index <= last_actual_date]
future_df = df_rebuilt[df_rebuilt.index > last_actual_date]

past_nulls = past_df['SP500_Close'].isna().sum()
future_non_nulls = future_df['SP500_Close'].notna().sum()

print(f"Past dates (<= {last_actual_date.strftime('%Y-%m-%d')}): {len(past_df)} rows")
print(f"- Null values in past: {past_nulls}")
if past_nulls > 0:
    print(f"  Warning: some past dates are missing prices: {past_df[past_df['SP500_Close'].isna()].index.strftime('%Y-%m-%d').tolist()}")

print(f"Future dates (> {last_actual_date.strftime('%Y-%m-%d')}): {len(future_df)} rows")
print(f"- Non-null values in future: {future_non_nulls}")
if future_non_nulls > 0:
    print(f"  Warning: some future dates have prices: {future_df[future_df['SP500_Close'].notna()].index.strftime('%Y-%m-%d').tolist()}")

# 6. Save back to the rebuilt file
df_save = df_rebuilt.reset_index(drop=True)
# Keep original date format string standard
df_save['Date'] = df_rebuilt.index.strftime('%Y-%m-%d')
df_save.to_csv(rebuilt_path, index=False)
print(f"\nSaved updated database to: {rebuilt_path}")
print(f"Original Null Count: {original_null_count} | New Null Count: {df_rebuilt['SP500_Close'].isna().sum()}")

# Print head and tail of the transition period
transition_start = last_actual_date - pd.Timedelta(weeks=4)
transition_end = last_actual_date + pd.Timedelta(weeks=4)
print("\n### Transition Period (4 weeks before and after last actual date):")
print(df_rebuilt.loc[transition_start:transition_end, ['SP500_Close']])
