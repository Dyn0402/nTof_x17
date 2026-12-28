"""slim.py -- wd_*.parquet -> wds.parquet: one row per plastic pulse >= 2 MeV: hit/acc flags per edge set, group and MeV of the largest wall group above its edge"""
import numpy as np,pandas as pd,sys
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import scint_cal as SC
ed=np.array([[SC.wall_MeV(SC.edge(f'W{a}{g+1}'),f'{a}{g+1}')[0] for g in range(4)] for a in 'ABCD']).astype('f4'); O=[]
for i in(0,1):
    d=pd.read_parquet(f'wall/wd_{i}.parquet'); d=d[(d.E>=2)|(d.E<0)]; A=d.arm.to_numpy(); w=np.stack([d[f'w{g}_0'].to_numpy() for g in range(4)],1); m=w>ed[A]; ww=np.where(m,w,0); g=ww.argmax(1); r=d[['f','arm','bar','t','E','Eo']].copy(); r['Eo']=r.Eo.fillna(0).astype('f4'); r['E']=r.E.astype('f4'); r['t']=r.t.astype('f4'); r['hit']=m.any(1); r['grp']=np.where(r.hit,g,-1).astype('i1'); r['wE']=ww.max(1); r['ngrp']=m.sum(1).astype('i1'); r['lr']=np.stack([d[f'l{k}'].to_numpy() for k in range(4)],1)[np.arange(len(d)),g]
    a=[]; 
    for s in range(1,5): W=np.stack([d[f'w{k}_{s}'].to_numpy() for k in range(4)],1); W=np.where(W>ed[A],W,0); a.append(W); 
    r['acc']=np.mean([(x>0).any(1) for x in a],0).astype('f4')
    for k in range(4): r[f'a{k}']=np.mean([(x.argmax(1)==k)&(x.max(1)>0) for x in a],0).astype('f4')
    O.append(r)
O=pd.concat(O); O.to_parquet('wall/wds.parquet',index=False); print(len(O))
