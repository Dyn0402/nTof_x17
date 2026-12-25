"""drate.py -- late (26-76 ms) random rate of D: gated tracks in chamber K per trigger of arm t with no wall and no plastic in K (no arrival time exists for D, so prompt + random), K = A, C, D. -> drate.csv"""
import sys; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/pairs'); from lib import *; import glob
T=load(['track_id'],arms='ACD',lo=26.); T=T[T.ms<76]; T['arm']=T.arm.astype(str); T['r']=T.run.astype(str)+'_'+T.subrun.astype(str); G={k:v for k,v in T.groupby('r')}; O=[]
for f in sorted(glob.glob(H+'../match/flags3/run_*.parquet')):
    g=G.get(os.path.basename(f)[:-8]); 
    if g is None: continue
    s=pd.read_parquet(f,columns=['eventId','t_ns','arm']+[c+a for a in 'ACD' for c in('wmv_','pmv_')]); s=s[s.t_ns.between(26e6,76e6)]; s['a']=s.arm.astype(str); 
    if not s.a.isin(list('ABCD')).any(): s['a']=s.arm.map(dict(zip((0,1,2,3),'ABCD'))).astype(str)
    for K in 'ACD':
        q=s[(s.a!=K)&s.a.isin(list('ABCD'))&(s['wmv_'+K].fillna(0)<8)&(s['pmv_'+K].fillna(0)<20)]; t=q.merge(g[g.arm==K],left_on='eventId',right_on='event_id').groupby('a').size()
        for a,n in q.groupby('a').size().items(): O.append((K,a,n,t.get(a,0)))
O=pd.DataFrame(O,columns=['K','trg','n','tracks']).groupby(['K','trg']).sum(); O['per1e5']=O.tracks/O.n*1e5; O.to_csv('drate.csv'); print(O)
