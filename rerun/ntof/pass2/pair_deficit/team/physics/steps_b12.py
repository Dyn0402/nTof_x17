"""steps_b12.py: DriftGas steps of 12B events for the digitiser; the four arms are all used as copies of A or C (local coordinates are the same)."""
import json,numpy as np,pandas as pd,uproot,glob
from quote import load
n,L,C=load('b12_'); f=(C.wall>=.285)&(C.plas>=3.2)
l=L[L.eventID.isin(C[f].eventID)&(L.tu.abs()<.5)&(L.tv.abs()<.5)]; k=l.groupby(['eventID','armID']).size()
al=L.groupby(['eventID','armID']).size()                       # all track-like leptons, any angle
P=k[k>=2].index; one=k[k==1].index; m2=al.reindex(one).to_numpy()>=2; N2=one[m2]; S1=one[~m2]; R=np.random.default_rng(2)
print('strata (tracked triggered arms): pair',len(P),'near (2nd lepton outside |tan|<0.5)',len(N2),'lone',len(S1)); json.dump(dict(pair=len(P),near=len(N2),lone=len(S1)),open('b12_strata.json','w'))
N2=N2[R.permutation(len(N2))[:400]]; S1=S1[R.permutation(len(S1))[:600]]
keep=pd.concat([pd.DataFrame(list(P),columns=['eventID','armID']).assign(kind='pair'),pd.DataFrame(list(S1),columns=['eventID','armID']).assign(kind='lone'),pd.DataFrame(list(N2),columns=['eventID','armID']).assign(kind='near')]); keep['g']=keep.eventID*4+keep.armID
G=set(keep.g); out=[]
for i,fp in enumerate(sorted(glob.glob('g4/b12_*_t0.root'))):
    for t in uproot.open(fp)['HitTree'].iterate(['eventID','trackID','armID','detType','u','v','w','edep','ke','time'],library='np',step_size='100 MB'):
        g=(t['eventID'].astype(np.int64)+i*10**8)*4+t['armID']; m=np.isin(g,np.fromiter(G,np.int64)); 
        if not m.any(): continue
        m&=(t['detType'].astype(str)=='DriftGas')&(t['edep']>0)&(t['time']<1e8); d=pd.DataFrame({c:t[c][m] for c in ('trackID','armID','u','v','w','edep','ke','time')}); d['g']=g[m]; out.append(d)
d=pd.concat(out).merge(keep[['g','kind']],on='g'); d['eventID']=d.g; d.to_parquet('b12_steps.parquet'); print(d.groupby('kind').g.nunique(),len(d),d.w.min(),d.w.max())
