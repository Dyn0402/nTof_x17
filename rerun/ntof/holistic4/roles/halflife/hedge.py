"""hedge.py -- the hydrogen edge (2.2 MeV line) in the plastic singles against time: SP histograms (20 mV bins) of all beam runs. Late constant part (28Al, cosmics, 8Li) from 60-79.5 ms, 12B by its own time. Prints ln ratio of slices and the gain fit."""
import numpy as np,sys; from load_util import *
H='/media/ucla/work/ntof_pass2/holistic4/halflife/'; sys.path.insert(0,H+'r2'); import os; os.chdir(H+'r2'); from base import RUN; os.chdir(H)
S=0; nb=0
for r in RUN: z=np.load(f'/media/dylan/data/x17/holistic2/lifetime/ev/{r}.npz'); S=S+z['SP']; nb+=(z['q']>7e11).sum()
AE=np.r_[np.arange(0,1000,20),np.arange(1000,3001,100)]; TS=np.array([3,5,8,12,20,30,45,60,79.5]); D=np.diff(TS)*1e-3*nb; e=np.exp(-TS[:-1]/29.2)-np.exp(-TS[1:]/29.2); c=(AE[1:]+AE[:-1])/2
np.savez('w/sp.npz',S=S,nb=nb,AE=AE,TS=TS)
for i in range(8):
    a,b=i//2,i%2; s=S[a,b]                       # time, mV
    # two-component solve with slices 45-60, 60-79.5: const k, 12B x
    M=np.stack([e[6:8],D[6:8]],1); sol=np.linalg.solve(M,s[6:8]); n=s-np.outer(e,sol[0])-np.outer(D,sol[1]); en=np.sqrt(s+np.outer(e**2,s[6:8].sum(0)*0)+ (np.outer(e,1/np.linalg.det(M)*np.hypot(D[7]*np.sqrt(s[6]),D[6]*np.sqrt(s[7]))))**2)
    k=(c>50)&(c<420); print('ABCD'[a]+str(b+1),'E',np.round(E_of(a,b,c[k]),2)[::1]); 
    for l,x in enumerate(('3-5','5-8','8-12','12-20','20-30','30-45')): print(f'  {x:6s}',np.round(np.log(np.maximum(n[l],1)/n[3])[k]-np.log(n[l][k].sum()/n[3][k].sum()),3))
    print('  slope ',np.round(np.gradient(np.log(n[3]),np.log(c))[k],1))
