import pandas as pd
import numpy as np
def get_weights_ffd(d, thres=1e-4):
    w, k = [1.], 1
    while True:
        w_ = -w[-1] / k * (d - k + 1)
        if abs(w_) < thres: break
        w.append(w_)
        k += 1
    return np.array(w[::-1])
def frac_diff_ffd(series, d, thres=1e-4):
    w = get_weights_ffd(d, thres)
    width = len(w) - 1
    df = pd.Series(index=series.index, dtype=float)
    for i in range(width, len(series)):
        window = series.iloc[i-width:i+1].values
        if pd.isna(window).any():
            continue
        val = np.dot(w, window)
        df.iloc[i] = val
    return df

df = pd.read_csv('../../../V3/models/SP500.csv')
v = df['SP500_M1980_F6'].rolling(4).std()
f = frac_diff_ffd(v, 0.5)

print("f isna sum:", f.isna().sum())
print("f isna indices:", f[f.isna()].index.tolist()[:10], "...", f[f.isna()].index.tolist()[-10:])
