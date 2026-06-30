import sys
import os
import time

os.environ["ALLOW_MPS_CHILD"] = "1"
os.environ["TORCH_MODE"] = "speed"

# Import original M1980_F12 to measure sequential MPS
from M1980_F12 import run_one_date

if __name__ == "__main__":
    start = time.time()
    run_one_date("2026-05-22")
    print("Time taken:", time.time() - start)
