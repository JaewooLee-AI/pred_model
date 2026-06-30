import sys
import os
import time
import multiprocessing as mp

os.environ["ALLOW_MPS_CHILD"] = "0"

with open('fast_M1980_F12.py', 'r') as f:
    code = f.read()

