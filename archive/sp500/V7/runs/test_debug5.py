import pandas as pd

df = pd.read_csv('../outputs/SP500_V5_Features.csv')
valid_idx = df.dropna(subset=['SP500_M1980_VOL4_F6_Frac']).index

print('First valid:', valid_idx[0], df.loc[valid_idx[0], 'Date'])
print('Last valid:', valid_idx[-1], df.loc[valid_idx[-1], 'Date'])

is_gap = not valid_idx.equals(pd.Index(range(valid_idx[0], valid_idx[-1]+1)))
print('Are there gaps?', is_gap)

if is_gap:
    missing = sorted(list(set(range(valid_idx[0], valid_idx[-1]+1)) - set(valid_idx)))
    print('Missing indices count:', len(missing))
    print('Missing indices:', missing[:20])
