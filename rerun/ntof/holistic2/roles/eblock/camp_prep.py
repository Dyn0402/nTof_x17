"""camp_prep.py -- one acquisition per production sub-run (the middle one of full size), slim trigger table, 20 job lists"""
import pandas as pd
d=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/ntof_registry.csv',low_memory=False); d=d[(d.excluded==False)&(d.rclass=='production')]; L=[];T=[]
for (r,s),g in d.groupby(['run','subrun']):
    g=g.sort_values('tag'); q=g[g.dec_gb>.85]; q=q if len(q) else g[g.dec_gb>=g.dec_gb.max()]; tag=q.tag.iloc[len(q)//2]
    try: t=pd.read_parquet(f'/media/ucla/work/ntof_pass2/triggers/triggers_run_{r}_{s}.parquet',columns=['tag','event_id','bunch','intensity_e10','has_beam','in_bunch','t_since_flash_ns','is_flash'])
    except FileNotFoundError: print('no triggers',r,s); continue
    t=t[t.tag==tag].drop_duplicates('event_id'); t['key']=f'run_{r}_{s}_{tag}'; T.append(t.drop(columns='tag')); L.append(f'run_{r} {s} {tag}')
T=pd.concat(T); T['key']=T.key.astype('category'); T.to_parquet('camp_trig.parquet'); print(len(L),len(T))
for i in range(20): open(f'condor/camp_{i}.txt','w').write('\n'.join(L[i::20])+'\n')
