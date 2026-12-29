"""prodrun.py -- gain of every production run from the lifetime event files (wall x plastic, beam, 20-79 ms: 12B): median pulse height above 1.25 x edge region per run and bar, relative to all runs. The energy there is a fixed function of mV, so the ratio of mV is used. -> prodrun.csv"""
import sys,numpy as np,pandas as pd,glob; sys.path.insert(0,'../halflife'); from load_util import mV_of; from ntof_calorimetry import scint_cal as S
BN='A1 A2 B1 B2 C1 C2 D1 D2'.split(); D={}; 
for f in sorted(glob.glob('/media/dylan/data/x17/holistic2/lifetime/ev/*.npz')):
    r=int(f[-10:-4]); z=np.load(f)
    if 'T' not in z.files: continue
    T=z['T']; q=z['q']/7e12; w=np.searchsorted(z['bn'],T['b']); w=np.clip(w,0,len(q)-1); k=(T['ctl']==0)&(T['t']>12)&(T['t']<79)&(q[w]>.1); T=T[k]; D[r]=(T,q[q>.1].sum())
O=[]
for i,b in enumerate(BN):
    lo=1.3*S.edge(b); 
    for r,(T,Q) in D.items():
        m=T[T['a']*2+T['bar']==i]; mv=mV_of(i//2,i%2,m['E']); v=mv[(mv>lo)&(mv<2.4*lo)]; n=len(v)
        if Q>3 and n>50: O.append(dict(run=r,bar=b,n=n,Q=Q,rate=n/Q,mean=v.mean(),e=v.std()/n**.5))
O=pd.DataFrame(O); g=O[O.run>=224508].groupby('bar'); O['rr']=O.rate/O.bar.map(g.rate.median()); O['mr']=O['mean']/O.bar.map(g['mean'].median()); O['er']=1/O.n**.5; O.to_csv('prodrun.csv',index=False); pd.set_option('display.width',200)
p=O.pivot(index='run',columns='bar',values='rr'); print(p[p.index<224530].round(2).to_string()); x=O[O.run>=224508]; print('spread of the rate above a fixed mV, all production runs:',x.groupby('bar').rr.std().round(3).to_dict(),'expected',x.groupby('bar').er.median().round(3).to_dict()); print(p[(p.index>=224508)&((p-1).abs().max(axis=1)>.12)].round(2).to_string()); print(sorted(D)[-50:])
