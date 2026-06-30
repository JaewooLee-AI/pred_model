import pandas as pd
import os

BASE_DIR = "/Users/jwlee/project/pred_model"
rebuilt_path = os.path.join(BASE_DIR, 'data/rebuilt/NASDAQ.csv')
raw_path = os.path.join(BASE_DIR, 'data/raw/^ndq_d.csv')

print(f"Loading rebuilt data from: {rebuilt_path}")
rebuilt_df = pd.read_csv(rebuilt_path)
if 'Date' not in rebuilt_df.columns and rebuilt_df.index.name == 'Date':
    pass
elif 'Date' in rebuilt_df.columns:
    rebuilt_df['Date'] = pd.to_datetime(rebuilt_df['Date'])
    rebuilt_df = rebuilt_df.set_index('Date')
rebuilt_df = rebuilt_df.sort_index()

print(f"Loading raw data from: {raw_path}")
raw_df = pd.read_csv(raw_path)
raw_df['Date'] = pd.to_datetime(raw_df['Date'])
raw_df = raw_df.set_index('Date').sort_index()

# Create a master index and ffill the raw Close prices
master_index = rebuilt_df.index.union(raw_df.index).sort_values()
raw_close_ffilled = raw_df['Close'].reindex(master_index).ffill()

# Update the target column
missing_before = rebuilt_df.get('NASDAQ_Close', pd.Series(dtype=float)).isna().sum() if 'NASDAQ_Close' in rebuilt_df.columns else len(rebuilt_df)
rebuilt_df['NASDAQ_Close'] = raw_close_ffilled.loc[rebuilt_df.index].round(2)

# Set future dates (dates strictly greater than the last available raw data date) to NaN
max_raw_date = raw_df.index.max()
future_mask = rebuilt_df.index > max_raw_date
rebuilt_df.loc[future_mask, 'NASDAQ_Close'] = pd.NA

missing_after = rebuilt_df['NASDAQ_Close'].isna().sum()

print(f"Update Summary:")
print(f" - Total rebuilt rows: {len(rebuilt_df)}")
print(f" - Missing NASDAQ_Close BEFORE: {missing_before}")
print(f" - Missing NASDAQ_Close AFTER:  {missing_after}")

# Save
rebuilt_df.to_csv(rebuilt_path, index=True, index_label='Date')
print("Successfully saved updated NASDAQ_Close to data/rebuilt/NASDAQ.csv")
