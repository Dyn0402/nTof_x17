"""gaps.py -- n_TOF beam bunches inside the joined range of a sub-run that have no DREAM burst (or were not joined), with their protons (yields/coinc bunch tables)"""
from common import *; import pandas as pd,numpy as np
B=pd.read_parquet('bursts.parquet'); f=glob.glob('../yields/coinc/*'); print(f[:4])
x=pd.read_parquet(f[0]); print(x.columns.tolist(),len(x)); print(x.head(3).T)
