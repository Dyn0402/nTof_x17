"""shape.py -- pulse shape against pulse height in run 224457 (split, before production) and 224570 (fan-out, production): median fwhm and median amp/amp_0. -> shape.csv"""
import numpy as np,pandas as pd; R=[]
for r in(224457,224570):
    z=np.load(f't6/red_{r}.npz'); c=np.sqrt(z['AC'][2:]*z['AC'][1:-1]); g=np.linspace(.8025,1.1975,80); w=np.linspace(.5,59.5,60)
    for b in 'A1 A2 B1 B2 C1 C2 D1 D2'.split():
        for i in range(1,len(c),2):
            q=[]
            for H,x in((z['G_'+b],g),(z['W_'+b],w)): h=H[1+i]+H[min(2+i,len(H)-1)]; k=np.cumsum(h); q.append(np.interp(h.sum()/2,k,x) if h.sum()>40 else np.nan)
            R.append(dict(run=r,bar=b,mV=c[i],r=q[0],w=q[1]))
R=pd.DataFrame(R); R.to_csv('shape.csv',index=False); R=R[R.mV>15]
for v in 'rw': print(v); print(R.pivot(index=['bar','run'],columns='mV',values=v).round(3 if v=='r' else 1).rename(columns=lambda x:round(x)).to_string())
