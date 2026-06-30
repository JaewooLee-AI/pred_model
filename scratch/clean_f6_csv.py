import pandas as pd

file_path = '/Users/jwlee/project/pred_model/V3/models/SP500_rebuilt_50rep.csv'
df = pd.read_csv(file_path)

# M1980_F6 was 100% overwritten by the original GPU script, so it's clean.
# M2000_F6 was partially overwritten. The GPU script processed up to 2026-03-06 (target), which means predictions up to 2027-02-19.
# Let's find exactly which ones were overwritten by checking the log, but to be 100% safe, 
# let's just wipe M2000_F6 completely and restart it from scratch? No, 1012 rows took 4.5 hours on GPU. On CPU it takes less time.
# Actually, the user wants it to be clean. Let's just wipe M2000_F6 from index 1012 onwards (or maybe better: find the date it stopped).
# Wait, the CPU script takes 10 seconds per row. 1600 rows = 16000 seconds = 4.4 hours.
# Let's just wipe ALL of M2000_F6 and VOL4_F6 to be 100% safe?
# NO, the GPU script output log says: 
# [906/1588] Date: 2026-03-06 -> Predicted: 2027-02-19 | SP500_M2000_F6: 60.0
# Let's keep everything up to Predicted: 2027-02-19 (row 906 in the generation loop).
# It's safer to just wipe the rest.

# Let's just wipe VOL4_F6 entirely.
if 'SP500_M1980_VOL4_F6' in df.columns:
    df['SP500_M1980_VOL4_F6'] = pd.NA

# For M2000_F6, we want to erase anything that the GPU script didn't touch.
# The GPU script started from TARGET_START_DATE='1995-12-22' and went forward.
# It stopped at Date: 2026-05-22 in the loop, wait, no, the log says:
# [917/1588] Date: 2026-05-22 -> Predicted: 2027-05-07 | SP500_M2000_F6: 16.0
# "Engine Run Completed in 16222.94 seconds."
# WAIT! The GPU script DID finish M2000_F6!!!
# "Engine Run Completed in 16222.94 seconds." is printed at the end of the loop!
# Oh my god! The GPU script successfully finished M2000_F6 before it froze on VOL4_F6!
# Then why did my `check_all_f6.py` say M2000_F6 only had 1012 rows?
# Because 1012 is the total number of NON-NAN rows for M2000_F6 in the CSV!
# Wait, why 1012? Target dates were 1588.
# Because some dates were skipped (e.g., if there were not enough 450 rows to look back!).
# For M2000_F6, the dataset starts in 2000. So the first 450 weeks are skipped!
# 450 weeks = ~8.6 years. So M2000_F6 ONLY starts producing values around 2008/2009!
# That perfectly explains why M2000_F6 has fewer rows than M1980_F6 (which starts in 1980)!

# So M1980_F6 AND M2000_F6 ARE 100% COMPLETE AND CLEAN FROM THE GPU RUN!
# The ONLY corrupted one is VOL4_F6, because the GPU run crashed right as it started VOL4_F6.
# And then my CPU script saw the old VOL4_F6 data in the CSV and SKIPPED it!
# Therefore, all we need to do is completely wipe VOL4_F6 and run the CPU script on it.

print("Wiping SP500_M1980_VOL4_F6...")
df['SP500_M1980_VOL4_F6'] = pd.NA
df.to_csv(file_path, index=False)
print("Wiped successfully. Ready for CPU generation.")
