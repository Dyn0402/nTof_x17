"""common.py -- data access, calibration and binning of data11"""
import numpy as np,pandas as pd,glob,os
from ntof_calorimetry import scint_cal as sc
BAR=[a+k for a in 'ABCD' for k in '12']; TB=10*10**(np.arange(0,27)/8.)            # us
TB=np.r_[TB,19980.]                                                              # last bin cut at the end of the record
RUNS={'none':(224345,224346,224347,224348,224349,224351,224353,224354),'B4C':(224450,224451,224452,224453,224454),'3He':(224457,224459)}; F12=dict(none=.154,B4C=.314,**{'3He':.9}); B12=4.868; CST=-.0466
CUT=6.5e12
def ev(r):
    z=np.load(f'e_{r}.npz'); L=z['L']; Q=z['Q']; E=np.zeros(len(L))
    for i,b in enumerate(BAR): m=L['bar']==i; E[m]=sc.plastic_MeV(L['mV'][m].astype(float),b,run=r)[0]
    return dict(L=L,E=E,Q=Q,c=(Q>=CUT).astype(int),t=L['t']/1e3)
def load(tg,runs=None):
    o={}
    for r in (runs or RUNS[tg]):
        try: o[r]=ev(r)
        except Exception: pass
    return o
def bg(tg,T,nb,Q): T=np.asarray(T)/1e3; return CST*np.diff(T)*nb/Q+F12[tg]*B12*29.14*(np.exp(-T[:-1]/29.14)-np.exp(-T[1:]/29.14))   # per 7e12 p, eight bars
def count(D,T,lo=3.,hi=7.,cls=None,bars=range(8)):
    """-> counts [bar,T], Q (7e12), bunches"""
    N=np.zeros((8,len(T)-1)); Q=0; nb=0
    for r,d in D.items():
        ok=(d['E']>=lo)&(d['E']<hi); q=d['Q']>0
        if cls is not None: ok&=d['c'][d['L']['b']]==cls; q&=d['c']==cls
        N+=np.histogram2d(d['L']['bar'][ok],d['t'][ok],[np.arange(9)-.5,T])[0]; Q+=d['Q'][q].sum()/7e12; nb+=q.sum()
    return N,Q,nb
