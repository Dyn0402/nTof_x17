"""rc.py <3he|none> -- clusters of the full ROOM1231 beam runs with the place of the capture (x,y,z), any plastic > 2.3 MeV or a track; -> run/room_<tg>.parquet"""
import sys,os,numpy as np,pandas as pd,uproot
tg=sys.argv[1]; sys.argv=['x']; os.chdir('/media/ucla/work/ntof_pass2/holistic10/room10'); sys.path[:0]=['.']; import ana10 as A
O=[]; pre={'3he':'h_','none':'n_'}[tg]; J={t:j for t,j in A.jobs(A.ME+'condor/prod.sub').items() if t.startswith(pre)}; n={}
for j in J.values(): n[j['lo']]=n.get(j['lo'],0)+j['n']
for t,j in J.items():
    f=A.ME+'eos/prod/'+t; x=uproot.open(f+'_clu.root')['clu'].arrays(['p','g','arm','ntr','kind','Z','vol','x','y','z','t','tu','tv','u','v','ke','dca'],library='np'); m=((x['p'].max(1)>2.3)|(x['ntr']>0))&(x['t']>1.008e6)&(x['t']<2e7)&(x['kind']!=3)
    q=pd.read_csv(f+'_tally.csv.gz',usecols=['vol','name','tag'],keep_default_na=False).drop_duplicates('vol').set_index('vol'); d=pd.DataFrame({k:v[m] for k,v in x.items() if v.ndim==1}|{f'p{i}':x['p'][m,i] for i in(0,1)}|{f'g{i}':x['g'][m,i] for i in range(4)}); d['name']=d.vol.map(q['name']).fillna(''); d['tag']=d.vol.map(q.tag).fillna(''); d['lo']=j['lo']; d['w']=A.ana.npulse(j['lo'],j['hi'])/n[j['lo']]; O.append(d)
d=pd.concat(O,ignore_index=True); r={(a,b):A.region(a,b) for a,b in d[['name','tag']].drop_duplicates().itertuples(index=False)}; d['reg']=[A.REG.index(r[k]) for k in zip(d['name'],d.tag)]; d.to_parquet('/home/dylan/.claude-alexandra/jobs/8c4d8ffe/tmp/refcap10/run/room_'+tg+'.parquet'); print(tg,len(d),d.w[d[['p0','p1']].max(1)>3].sum())
