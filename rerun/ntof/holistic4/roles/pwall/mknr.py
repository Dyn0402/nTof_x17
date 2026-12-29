"""mknr.py -- wide_0/1.parquet with the energies converted from scint_cal to spec's response (resp_2_K) -> nr/"""
import pandas as pd,numpy as np,scint_cal as SC
R=pd.read_csv('nr/resp.csv').set_index('bar'); g=np.linspace(0,60,12001)
f=lambda L,p:np.where(L<p.L0,p.k*L,p.k*(p.L0+(L-p.L0)/(1+p.c*np.maximum(L-p.L0,0))))
for i in(0,1):
    d=pd.read_parquet(f'wide_{i}.parquet')
    for c,bb in(('E',lambda b:b),('Eo',lambda b:3-b)):
        v=d[c].to_numpy(float).copy()
        for a in range(4):
            for b in(1,2):
                m=(d.arm.to_numpy()==a)&(bb(d.bar.to_numpy())==b); n=f'{"ABCD"[a]}{b}'; v[m]=np.interp(SC.plastic_mV(v[m],n),f(g,R.loc[n]),g)/SC.LE
        d[c]=v.astype('f4')
    d.to_parquet(f'nr/wide_{i}.parquet',index=False)
