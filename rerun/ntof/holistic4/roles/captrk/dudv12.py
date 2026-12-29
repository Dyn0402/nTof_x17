"""dudv12.py -- |du| and |dv| at the mesh of the digitised 12B pairs (geant's order of the two tracks, truth2.py) -> dig/dudv12.parquet; the larger one must reproduce geant's s"""
import numpy as np,pandas as pd; G='/media/ucla/work/ntof_pass2/holistic2/geant/'; K=['event','arm']; O=[]
S=pd.concat([pd.read_parquet(G+f'dig/sel_{a}.parquet') for a in 'AC']); S=S[S.kind=='pair']
for tag,g in S.groupby('tag'):
    t=pd.read_parquet(G+f'sim/prod/{tag}_tracks.parquet',columns=K+['u','v','w','tu','tv','full','ke','op']); t=t[t.full&(t.tu.abs()<.5)&(t.tv.abs()<.5)].merge(g[K+['key','s']],on=K); t['um']=t.u+t.tu*(35.1-t.w); t['vm']=t.v+t.tv*(35.1-t.w); t['beta']=t.op=='Radioactivation'; t=t.sort_values(['beta','ke'],ascending=False); q=t.drop_duplicates('key'); r=t[t.duplicated('key')].drop_duplicates('key'); z=q.merge(r,on='key',suffixes=('','2'),validate='one_to_one'); O.append(pd.DataFrame(dict(key=z.key,s=z.s,du=abs(z.um-z.um2),dv=abs(z.vm-z.vm2))))
O=pd.concat(O); d=abs(np.maximum(O.du,O.dv)-O.s); print(len(O),'of',len(S),'same s within .1 mm: %.4f'%(d<.1).mean()); O.drop(columns='s').to_parquet('dig/dudv12.parquet')
