"""treeoff.py run sub -- per (bunch, detector tree) median hit time against the corrected prediction (slim dt_ns), and what it does to the match"""
from common import *; import pandas as pd,numpy as np
pd.set_option('display.width',220)
run,sub=sys.argv[1:3]
e=pd.concat([pd.read_parquet(f).assign(nt=int(f.split('_')[-2])) for f in glob.glob(f'slimev/{run}_{sub}_2*_events.parquet')]); e=e[e.is_flash==0]
h=pd.read_parquet(f'{OUTP}/slim/ntof_hits_{run}_{sub}.parquet',columns=['eventId','det','detn','dt_ns','amp','is_control'])
h=h[(h.is_control==0)&(h.dt_ns.abs()<150)]; h=h.merge(e[['eventId','bunch','nt','matched','t_pred_ns']],on='eventId')
bt=pd.read_parquet('bunch_all.parquet'); bt=bt[(bt.run==run)&(bt.subrun==sub)]
h['T']=h.det
# largest hit per event and tree
i=h.groupby(['eventId','det']).amp.idxmax(); L=h.loc[i]
for d in (0,4): print('det',d,'amp quant',L[L.det==d].amp.quantile([.1,.5,.9]).tolist())
big=L.groupby('det').amp.transform(lambda x:x.quantile(.4)); L=L[(L.amp>big)]
P=L.groupby(['nt','bunch','det']).dt_ns.agg(['median','size']); P=P[P['size']>=6]['median'].unstack('det')
b=bt.set_index(['ntof_run','bunch']); b.index.names=['nt','bunch']; P['E']=b.intensity_e10.reindex(P.index); f=e.groupby(['nt','bunch']).matched.agg(['mean','size']); P['f']=f['mean'].reindex(P.index)
c=[x for x in range(8)]
print('median per tree by intensity type'); print(P.groupby(P.E<600)[c].median().round(1)); print('robust sigma'); print(P.groupby(P.E<600)[c].agg(lambda x:1.48*np.nanmedian(abs(x-np.nanmedian(x)))).round(1))
Q=P[c]-P[c].median(); print('fraction |tree offset|>10 ns by type'); print((Q.abs()>10).groupby(P.E<600).mean().round(3))
P['mx']=Q.abs().max(axis=1); print(P.groupby(pd.cut(P.mx,[0,3,6,10,15,20,30,60,150])).f.agg(['mean','size'])); 
print(P[P.f<.75].round(1).head(12).to_string())
P.to_parquet(f'treeoff_{run}_{sub}.parquet')
