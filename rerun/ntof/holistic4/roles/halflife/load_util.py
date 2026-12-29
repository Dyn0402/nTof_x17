"""load_util.py -- energy <-> mV of the lifetime analysis (copied from holistic2/lifetime/ev.py)"""
import numpy as np,pandas as pd
K=np.array([[38.55,42.87],[50.,50.],[71.22,68.25],[45.64,58.01]]); _r=pd.read_csv('/media/ucla/work/ntof_pass2/holistic/calo/b12_response.csv'); F=_r.f.to_numpy().reshape(4,2); C=_r.c.to_numpy().reshape(4,2)
def E_of(a,b,mv): P=mv/K[a,b]; return P/np.maximum(F[a,b]-C[a,b]*P,.05)
def mV_of(a,b,E): return K[a,b]*F[a,b]*E/(1+C[a,b]*E)
