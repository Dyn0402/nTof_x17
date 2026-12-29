import sys,os,numpy as np,pandas as pd,uproot,glob
from collections import defaultdict
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic3/room'); import ana
R='/media/ucla/work/ntof_pass2/holistic3/room/'
for s,d,sub in(('nph','nplate','nplate'),('npn','nplate','nplate'),('b4n','b4n','b4n')):
    J={t:j for t,j in ana.jobs([R+f'condor/{sub}.sub']).items() if t.startswith(s+'_') and os.path.exists(R+f'eos/{d}/{t}_clu.root')}
    n=defaultdict(int)
    for j in J.values(): n[j['lo']]+=j['n']
    O=[];L=[]
    for t,j in J.items():
        w=ana.npulse(j['lo'],j['hi'])/n[j['lo']]
        a=uproot.open(R+f'eos/{d}/{t}_clu.root')['clu'].arrays(['t','g','p','l','kind','Z','A','vol','arm','x','y','z','st','E0','ev'],library='np'); k=a['kind']==3
        q=pd.DataFrame({c:a[c][k] for c in('t','l','Z','A','vol','arm','x','y','z','st','E0','ev')}); q[['p0','p1']]=a['p'][k]; q[['g0','g1','g2','g3']]=a['g'][k]; q['w']=w; q['lo']=j['lo']; q['job']=t; O.append(q)
        y=pd.read_csv(R+f'eos/{d}/{t}_tally.csv.gz'); y['w']=w; y['lo']=j['lo']; y['nw']=y.n*w; y['nw2']=y.n*w*w; L.append(y)
    O=pd.concat(O); O.to_parquet(f'/media/ucla/work/ntof_pass2/holistic5/chain/dec_{s}.parquet')
    L=pd.concat(L); g=L.groupby(['kind','name','tag','mat','Z','A','tb','lo'])[['n','nw','nw2']].sum().reset_index(); g.to_parquet(f'/media/ucla/work/ntof_pass2/holistic5/chain/tal_{s}.parquet')
    print(s,len(J),len(O),len(g)); q=O[(O[['p0','p1']].max(axis=1)>.6)]; print(q.groupby(['Z','A']).w.agg(['sum','size']).sort_values('sum',ascending=False).head(14))
