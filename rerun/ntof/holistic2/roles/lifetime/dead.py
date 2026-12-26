"""dead.py -- pulse-pair resolution and rate per channel against time -> dead.csv: fraction of pulses that follow a pulse too closely to be separated"""
import numpy as np,glob,pandas as pd
G=np.zeros((2,8,100)); nb=0; 
for f in glob.glob('ev/2*.npz'):
    z=np.load(f); 
    if 'T' in z.files: G+=z['GAP']; nb+=(z['q']>1e11).sum()
TS=np.array([3,5,8,12,20,30,45,60,79.5]); ge=10**np.linspace(1.5,6.5,101); rows=[]
for k,nm,nch in((0,'plastic >= 50 mV',8),(1,'wall top pulses >= 4 mV',16)):
    for i in range(8):
        h=G[k,i]; r=h.sum()/nb/nch/(TS[i+1]-TS[i])*1e3   # Hz per channel
        lam=h[(ge[:-1]>2e3)&(ge[1:]<2e4)].sum()/(2e4-2e3)  # true pairs per ns at long gaps
        dens=h/np.diff(ge); ok=np.flatnonzero(dens>.5*lam); g0=ge[ok[0]]; miss=1-h[ge[1:]<=1000].sum()/(lam*1e3); rows.append(dict(what=nm,t=f'{TS[i]}-{TS[i+1]}',rate_Hz=r,gap50_ns=g0,lost=r*g0*1e-9,short_excess=-miss))
R=pd.DataFrame(rows); R.to_csv('dead.csv',index=False); print(nb); print(R.to_string())
print((G[0,4]/np.diff(ge)/ (G[0,4][(ge[:-1]>2e3)&(ge[1:]<2e4)].sum()/1.8e4)).round(2)[:45]); print(ge[:45].astype(int))
