import pandas as pd
d=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv',low_memory=False); d=d[(d.excluded==False)&(d.rclass=='production')&(d.dec_gb>.85)&(d.redecode==False)]
W=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/pass2/r4/cal/hv_exclude.csv')
out=[]
for r,k in ((79,.2),(79,.8),(86,.5),(88,.5),(98,.5),(102,.5),(108,.5),(112,.5),(116,.3),(118,.6),(124,.5),(132,.5),(147,.6),(152,.5),(156,.3),(162,.2)):
    q=d[d.run==r].sort_values('tag'); x=q.iloc[int(k*len(q))]; out.append(f'run_{r} {x.subrun} {x.tag}')
open('list_fetch.txt','w').write('\n'.join(out)+'\n'); print('\n'.join(out))
