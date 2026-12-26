"""cosflags.py -- coincidence flags of the beam-off tables (r4 keeps the old ones): share of gated tracks with their own wall/plastic, by run and 'clean_beam_off' type"""
from cm import *; import pandas as pd,numpy as np
r=pd.read_csv(REPO+'/rerun/ntof/ntof_registry.csv'); c=r[r.rclass=='cosmic']; ty=c.groupby(['run','subrun']).beam_state.first(); R=[]
for f in sorted(glob.glob('cache/acd/*cos*.parquet')):
    d=pd.read_parquet(f); k=os.path.basename(f)[4:-8]; run,sub=int(k[:k.index('_')]),k[k.index('_')+1:]
    for a in 'ACD':
        q=d[(d.arm==a)&d.gated.astype(bool)]; W,L=(q[f'{x}_{a}'].astype('boolean') for x in('wall','plastic')); R.append(dict(run=run,type=ty.get((run,sub)),arm=a,n=len(q),null=int(W.isna().sum()),wall=int(W.fillna(False).sum()),plastic=int(L.fillna(False).sum()),coinc=int((W&L).fillna(False).sum()),coinc_this=int(q.coinc_this_arm.fillna(0).sum()),trig_this=int(q.trig_this_arm.sum()),qrel=int(q.q_rel.notna().sum()),tarr=int(q.t_arr_ns.notna().sum())))
R=pd.DataFrame(R); S=['n','null','wall','plastic','coinc','coinc_this','trig_this','qrel','tarr']; print(R.groupby(['type','arm'])[S].sum()); g=R.groupby(['run','arm'])[S].sum(); g['f']=g.coinc/(g.n-g.null).clip(lower=1); print(g.f.unstack().round(3).join(g.n.unstack().add_prefix('n_')).join(g.null.unstack().add_prefix('null_')).to_string())
