import numpy as np
def get_weights_ffd(d, thres=1e-4):
    w, k = [1.], 1
    while True:
        w_ = -w[-1] / k * (d - k + 1)
        if abs(w_) < thres: break
        w.append(w_)
        k += 1
    return np.array(w[::-1])

print("width=", len(get_weights_ffd(0.5)))
