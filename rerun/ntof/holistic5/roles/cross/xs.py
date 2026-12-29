"""xs.py -- crossing electrons of the full isotropic source: inner aim box (pairs2/sim) + ring box + rest of 4 pi (cross/sim). Same selection as model3.crossing()."""
import sys,os,glob; P2='/media/ucla/work/ntof_pass2/holistic4/pairs2'; HERE='/media/ucla/work/ntof_pass2/holistic5/cross'; sys.path.insert(0,P2); os.chdir(P2)
import numpy as np,pandas as pd,simlib; from simlib import read,twoarm; os.chdir(HERE)
FLD=dict(pl=85985,wa=38871,li=139281,ls=53675,ch=None)
def files(c,part): return sorted(f[:-6] for f in glob.glob((P2+'/sim/' if part=='in' else HERE+'/sim/')+(f'{c}_[0-9]*' if part=='in' else f'{part}_{c}_*')+'_n.txt'))
def crossing(classes=('pl','wa','li','ls'),parts=('in','box','iso'),verbose=True,**k):
    J=[]
    for c in classes:
        for p in parts:
            b=files(c,p)
            if not b: print('no',c,p); continue
            d,N=read(b,seed=1+10*parts.index(p),**k); j=twoarm(d); j['wt']=j.wt1*j.h*FLD[c]/N; j['cls']=c; j['part']=p; J.append(j)
            if verbose: ac=j[(j.arm1+j.arm2)==5]; ac=ac[ac.arm1>1]; print(c,p,'born %.0f'%N,'A-C ordered pairs',len(ac),'weight %.4f'%ac.wt.sum(),'effective n %.0f'%(ac.wt.sum()**2/max((ac.wt**2).sum(),1e-12)))
    return pd.concat(J,ignore_index=True)
