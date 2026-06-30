import pandas as pd
import datetime

import os
# 1. Load SP500 model dates
base_dir = os.path.dirname(os.path.abspath(__file__))
model_df = pd.read_csv(os.path.join(base_dir, 'data', 'rebuilt', 'SP500.csv'))
actual_dates = set(model_df['Date'].astype(str).tolist())

# 2. Generate Expected Dates based on the logic
# START_DATE = '1995-01-01'
# End date: let's use the maximum date in the model_df minus 50 weeks as a proxy, 
# or just generate all Fridays from 1995-01-01 to today (2026-06-11)
start_date = pd.to_datetime('1995-01-01')
end_date = pd.to_datetime('2026-06-11') # Today

# Generate all Fridays between start and end
fridays = pd.date_range(start=start_date, end=end_date, freq='W-FRI')

# Add 50 weeks to each Friday
expected_target_dates = [ (f + pd.Timedelta(weeks=50)).strftime('%Y-%m-%d') for f in fridays ]

# 3. Check for missing dates
missing_in_model = []
for expected_date in expected_target_dates:
    if expected_date not in actual_dates:
        missing_in_model.append(expected_date)

# 4. Check for extra dates in model that are not expected (optional but good for validation)
expected_set = set(expected_target_dates)
extra_in_model = [d for d in actual_dates if d not in expected_set and pd.to_datetime(d) >= pd.to_datetime(expected_target_dates[0])]

print(f"Total Expected Target Dates (Fridays + 50 weeks): {len(expected_target_dates)}")
print(f"Total Actual Dates in SP500.csv: {len(actual_dates)}")

print("\n--- Missing Dates in SP500.csv ---")
if missing_in_model:
    print(f"Found {len(missing_in_model)} missing dates.")
    print("First 10 missing dates:", missing_in_model[:10])
    print("Last 10 missing dates:", missing_in_model[-10:])
else:
    print("No missing dates! All expected target dates exist in SP500.csv.")

print("\n--- Extra Dates in SP500.csv (Not matching expected Fridays + 50w) ---")
if extra_in_model:
    print(f"Found {len(extra_in_model)} extra dates.")
    print("First 5 extra dates:", sorted(extra_in_model)[:5])
else:
    print("No extra dates. Clean match.")

