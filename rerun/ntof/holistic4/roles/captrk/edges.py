"""edges.py -- tracked capture triggers of the capsule with the plastic edges of role response (tube law) against the old ones; edges moved by their errors -> edges.csv"""
from simcap import *; OE=dict(A1=3.07,A2=2.92,C1=2.12,C2=2.38); NE=dict(A1=(3.07,.05),A2=(2.94,.04),C1=(2.09,.06),C2=(2.50,.04)); fs=sorted(glob.glob('sim/al_*_arms.parquet')); O=[]
A=pd.concat([pd.read_parquet(f).assign(job=k) for k,f in enumerate(fs)]); t=pd.concat([pd.read_parquet(f.replace('_arms','_tracks'),columns=['event','arm','full','tu','tv']).assign(job=k) for k,f in enumerate(fs)]); t=t[t.full&(t.tu.abs()<.5)&(t.tv.abs()<.5)].drop_duplicates(['job','event','arm']); A=A.merge(t[['job','event','arm']],on=['job','event','arm'])
for a,i in (('A',2),('C',3)):
    z=A[A.arm==i]; P,G=z[['pL','pR']].to_numpy(float),z[['g0','g1','g2','g3']].to_numpy(float); n={}
    for v in ('old','new','up','down'):
        f=np.array([1. if v=='old' else OE[a+b]/(NE[a+b][0]+(NE[a+b][1] if v=='up' else -NE[a+b][1] if v=='down' else 0)) for b in '12']); n[v]=np.mean([np.asarray(SC.triggers(P*f,G,a,np.random.default_rng([s,i]))[0]).sum() for s in range(12)])
    O.append(dict(arm=a,new_over_old=n['new']/n['old'],up=n['up']/n['new'],down=n['down']/n['new'],n=n['new']))
O=pd.DataFrame(O); O.to_csv('edges.csv',index=False); print(O.round(4).to_string())
