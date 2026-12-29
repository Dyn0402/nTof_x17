"""where2.py -- where do Geant4's DIRECT (< 1 ms) and wandered low and hard pulses of other captures come from (element, region)? full_*.npz of ref3 with region() of its build.py. -> where2.csv"""
import numpy as np,pandas as pd,re
H='/media/ucla/work/ntof_pass2/holistic3/ref3/room2/'; b_=open(H+'build.py').read(); exec(b_[b_.index('REG='):b_.index("if __name__")]); R=[]
t_=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic4/hallfe/tal.parquet')[['name','tag']].drop_duplicates(); reg={n:region(n,t) for n,t in zip(t_.name,t_.tag)}; tg=dict(zip(t_.name,t_.tag))
print({k:sum(v==k for v in reg.values()) for k in set(reg.values())})
for p,s in(('none','npn'),('B4C','b4n'),('3He','nph')):
    x=dict(np.load(H+f'full_{s}.npz',allow_pickle=True)); 
    if p=='none': print({k:(v.shape if hasattr(v,'shape') else v) for k,v in x.items()})
    nm=x['names'].astype(str)[x['nm']]; ms=x['t']/1e6; k=(ms>1.0079)&(ms<19.95)&(x['kind']!=3)
    y=np.load(f'/media/ucla/work/ntof_pass2/holistic4/hard/mc_{p}.npz',allow_pickle=True); key=lambda q:q['t']*1.0+1e-3*q['x']; u,i0=np.unique(np.round(key(y),4),return_index=True); j=np.searchsorted(u,np.round(key(x),4)).clip(0,len(u)-1); ok=np.abs(u[j]-key(x))<1e-3; print(p,'matched',ok.mean()); x['E0']=np.where(ok,y['E0'][i0[j]],np.nan)
    dl=ms-72.2985*19.5/np.sqrt(x['E0'])*1e-3
    d=pd.DataFrame(dict(per=p,Z=np.where(x['kind']==1,x['Z'],-1),reg=[reg.get(n,'?') for n in nm],name=nm,part=np.where(dl>1,'wand','dir'),w=x['w'],low=(x['e']>1)&(x['e']<2.5),hard=(x['e']>3)&(x['e']<7)))[k]
    d['lo']=d.w*d.low; d['ha']=d.w*d.hard; R.append(d[d.low|d.hard])
if R:
    R=pd.concat(R); R.to_parquet('where2.parquet'); g=R[R.Z!=1].groupby(['reg','per','part'])[['lo','ha']].sum().unstack(['per','part']).fillna(0); print(g.round(0).to_string()); g=R[R.Z!=1].groupby(['Z','per','part'])['ha'].sum().unstack(['per','part']).fillna(0); print(g[g.sum(axis=1)>3].round(0).to_string())
    q=R[(R.Z!=1)&(R.part=='dir')].groupby(['per','name']).ha.sum().reset_index().sort_values('ha',ascending=False)
    for p in('none','B4C','3He'): print(p,q[q.per==p].head(22)[['name','ha']].round(1).values.tolist())
