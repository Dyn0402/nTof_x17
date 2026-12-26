"""a9.py -- recovery of D (and A, C) against pulse intensity, and stability of the recovery time per channel: when does the working share of a view pass 50 % / 90 % ?"""
import numpy as np,pandas as pd,glob
from rerun.ntof.ringing.char_all import trigtime
B=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/match/bunch_all.parquet',columns=['bunch','intensity_e10','run','subrun'])
rows=[]
for f in sorted(glob.glob('scan*_run_*_[xy].npz')):
    q=f[:-4].split('_'); arm=q[0][4:] or 'D'; run='_'.join(q[1:3]); sub='_'.join(q[3:5]); tag='_'.join(q[5:8]); p=q[8]; z=np.load(f); L=(~np.unpackbits(z['blocked'],axis=1).astype(bool)&~z['never']).sum(1)/(~z['never']).sum()
    bn=trigtime(run,sub).bunch.reindex(z['ev']).to_numpy(); rows.append(pd.DataFrame(dict(arm=arm,run=run,sub=sub,p=p,ms=z['ms'],L=L,bunch=bn)))
T=pd.concat(rows).merge(B.rename(columns={'subrun':'sub'}),on=['run','sub','bunch'],how='left'); T=T[T.ms.notna()]
print('intensity [1e10 p]',T.drop_duplicates(['run','sub','bunch']).intensity_e10.describe().round(0).to_dict())
T['cls']=pd.cut(T.intensity_e10,[100,600,1200],labels=['parasitic (~4e12)','dedicated (~8e12)']); E=np.arange(1,31,1.); c=(E[1:]+E[:-1])/2; out=[]
for k,g in T.dropna(subset=['cls']).groupby(['arm','run','p','cls'],observed=True):
    y=g.groupby(np.digitize(g.ms,E)).L.mean().reindex(range(1,len(E))).to_numpy(); t=[c[np.flatnonzero(y>=u)[0]] if (y>=u).any() else np.nan for u in (.5,.8,.95)]; out.append(k+(g.bunch.nunique(),)+tuple(t)); 
R=pd.DataFrame(out,columns=['arm','run','view','pulse','bunches','t50_ms','t80_ms','t95_ms']); print(R.to_string(index=False)); R.to_csv('recovery_vs_intensity.csv',index=False)
