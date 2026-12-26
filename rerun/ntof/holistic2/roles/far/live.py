"""live.py -- live seconds of DREAM in 25-76 ms, runs >= 84 (trigger's livetime_sub.csv), per ms bin -> live.csv"""
import numpy as np,pandas as pd
L=pd.read_csv('../../holistic/trigger/livetime_sub.csv'); L['r']=L.run.str[4:].astype(int); L=L[L.r>=84]
q=L[(L.lo>=24.9)].copy(); print(sorted(set(zip(L.lo,L.hi)))[-14:]); g=q.groupby(['lo','hi']).agg(ms_total=('ms_total','sum'),k_all=('k_all','sum'),k_live=('k_live','sum')); g['live_s']=q.groupby(['lo','hi']).apply(lambda z:(z.k_all/(z.k_live/z.live_ms*z.ms_total).clip(lower=1e-9)*z.ms_total).sum()/1e3); g['frac']=g.live_s/g.ms_total*1e3; print(g); 
r=L[L.lo<1.06].groupby('run').nb.sum(); print('bunches',r.sum()); g.to_csv('live.csv')
