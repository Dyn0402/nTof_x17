"""xel.py -- the two answers on X-ray points: what are the 'electrons own' points (f>=.85) that role geant subtracted?"""
import pandas as pd,numpy as np,sys
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/geant'); sys.argv=['x']
from second import *
D=pd.read_parquet('/media/ucla/work/ntof_pass2/holistic/close/pairb_digi.parquet'); T=pd.read_parquet(S+'dig/truth_normal.parquet')
for a in 'AC':
    d=D[D.arm==a]; h=d[d.fm>=.85]; print(a,'digi pairs',len(d),'point-like',len(h),'kinds',h.kind.value_counts().to_dict() if 'kind' in h else list(h.columns)); print('  share of weight',round(h.wt.sum()/d.wt.sum(),3),'largest weights',(h.wt/h.wt.sum()).nlargest(4).round(2).tolist(),'n_eff',round(h.wt.sum()**2/(h.wt**2).sum(),1)); print(h.groupby('kind').wt.sum()/d.wt.sum() if 'kind' in h else '')
    E=ev(a); t=T[T.arm==G4[a]]; w=t['w_'+PL]
    for k in ('pair','near','lone'):
        n=E[(E.kind==k)&E.new]; hi=n.keep_all&(n.fm>=.85); print('   new sample',k,len(n),'pointlike',hi.sum(),'per1e5 %.1f'%(1e5/.895*w[t.kind==k].sum()/w.sum()*hi.sum()/max(len(n),1)), 'xr in truth among them', end=' '); s=pd.read_parquet(S+f'dig/sel_{a}.parquet').set_index('key'); print(int(s.xr.reindex(n.key[hi]).sum()) if 'xr' in s else '-')
