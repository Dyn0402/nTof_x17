"""al28.py -- 28Al activity per proton before and after 28 July from wall singles (>=15 mV) in windows without protons: Poisson-weighted fit of constant (common to all runs) + a x 28Al index, one a per run -> al28.csv"""
import numpy as np,pandas as pd
Z=pd.read_csv('../../holistic/yields/zero_table.csv'); Z=Z[(Z.run!=224529)&(Z.gap>2.3)]; t=.0792; runs=sorted(Z.run.unique()); y=Z.w15/t; s=np.sqrt(np.maximum(Z.w15.rolling(9,1).mean(),1))/t
for free in(0,1):
    k=[np.where(Z.run==r,Z['28Al'],0) for r in runs]+([np.where(Z.run==r,1.,0) for r in runs] if free else [np.ones(len(Z))]); A=np.array(k).T/s.values[:,None]; C=np.linalg.inv(A.T@A); p=C@A.T@(y/s).values; c2=(((y/s).values-A@p)**2).sum()/(len(y)-len(p))
    R=pd.DataFrame(dict(run=runs,index_mean=[Z[Z.run==r]['28Al'].mean() for r in runs],index_rms=[Z[Z.run==r]['28Al'].std() for r in runs],a=p[:len(runs)],err=np.sqrt(np.diag(C)[:len(runs)]*c2))); print('free constants' if free else 'common constant',p[len(runs):].round(0),'chi2/dof',round(c2,2)); print(R.round(2).to_string())
    if not free: R.to_csv('al28.csv',index=False)
