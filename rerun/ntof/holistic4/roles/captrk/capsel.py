"""capsel.py -- capture events for the digitiser from sim2/ (steps).  Every own-arm event of A, C with a gated track and trigger probability pt > .02 (scint_cal, 25 draws) gets its class as in geant's truth2.py: pair, xray, near, lone.
-> dig/truth.parquet (all, weight pt, both sources), dig/sel_{A,C}.parquet (events to digitise, rep = copy number, key unique per copy), dig/steps_{A,C}.parquet"""
import sys,glob,os,numpy as np,pandas as pd,pyarrow.parquet as pq; W2='/media/ucla/work/ntof_pass2/'; sys.path[:0]=[W2+'holistic2/geant',W2+'holistic2/escale','/home/dylan/PycharmProjects/nTof_x17/ntof_calorimetry']; import scint_cal as SC; from truth2 import grp
K=['event','arm']; GAP={2:27.7,3:29.1}; REP=dict(pair=(6,10),near=(1,1),xray=(1,1),lone=(1,1)); MAXN=dict(near=400,xray=200,lone=200)
def truth(b,job):
    n=int(open(b+'_n.txt').read()); a=pd.read_parquet(b+'_arms.parquet'); a=a[(a.arm>=2)&(a.wall_max>=.2)&(a.plas_max>=1.5)]; a['pt']=0.
    for i in (2,3):
        m=(a.arm==i).to_numpy(); r=np.random.default_rng([1229,job,i]); P,G=a.loc[m,['pL','pR']].to_numpy(float),a.loc[m,['g0','g1','g2','g3']].to_numpy(float); a.loc[m,'pt']=np.mean([np.asarray(SC.triggers(P,G,'DBAC'[i],r)[0]) for _ in range(25)],0)
    a=a[a.pt>.02][K+['pt']]; t=pd.read_parquet(b+'_tracks.parquet'); t=t[t.full&(t.arm>=2)].merge(a,on=K); t['ins']=(t.tu.abs()<.5)&(t.tv.abs()<.5); t['um']=t.u+t.tu*(35.1-t.w); t['vm']=t.v+t.tv*(35.1-t.w); g=t.groupby(K).agg(n=('ins','size'),k=('ins','sum'),pt=('pt','first')).reset_index(); e=g[g.k>=1].copy()
    x=pd.read_parquet(b+'_xray.parquet'); m=pd.MultiIndex.from_frame(e[K]).isin(pd.MultiIndex.from_frame(x[K])); e['kind']=np.select([e.k>=2,m,e.n>=2],['pair','xray','near'],'lone'); p=t[t.ins].merge(e.loc[e.kind=='pair',K],on=K).sort_values(K+['ke'],ascending=[True,True,False],kind='stable'); p['r']=p.groupby(K).cumcount(); q,r=p[p.r==0],p[p.r==1]; z=q.merge(r,on=K,suffixes=('1','2'),validate='one_to_one'); z['s']=np.maximum(abs(z.um1-z.um2),abs(z.vm1-z.vm2)); z['du']=abs(z.um1-z.um2); z['dv']=abs(z.vm1-z.vm2); z['born']=grp(z.ov2.astype(str))
    e=e.merge(z[K+['s','du','dv','born','ke1','ke2']],on=K,how='left').assign(job=job,tag=os.path.basename(b),src='capsule' if '/al_' in b else 'frames'); assert e.loc[e.kind=='pair','s'].notna().all(); return n,e
if __name__=='__main__':
    B=sorted(f[:-6] for f in glob.glob('sim2/*_n.txt')); N={'capsule':0,'frames':0}; L=[]
    for j,b in enumerate(B): n,e=truth(b,j); N[e.src.iloc[0]]+=n; L.append(e)
    T=pd.concat(L,ignore_index=True); T['N']=T.src.map(N); T.to_parquet('dig/truth.parquet'); print(N); print(T.groupby(['src','arm','kind']).pt.agg(['size','sum']).unstack().round(0).to_string())
    for i,a in ((2,'A'),(3,'C')):
        t=T[T.arm==i]; r=np.random.RandomState(90+i); S=[]
        for sr in ('capsule','frames'):
            for k in REP:
                q=t[(t.src==sr)&(t.kind==k)]; m=MAXN.get(k,10**9)//(1 if sr=='capsule' else 2); q=q if len(q)<=m else q.sample(m,random_state=r); S+= [q.assign(rep=c) for c in range(REP[k][sr!='capsule'])]
        s=pd.concat(S); s['key0']=s.job.astype('int64')*10**8+s.event.astype('int64')*4+s.arm; s['key']=s.key0*10+s.rep; s=s.sample(frac=1,random_state=r).reset_index(drop=True); assert s.key.is_unique; s.to_parquet(f'dig/sel_{a}.parquet'); X=[]
        for tag,g in s.groupby('tag'):
            f=pq.ParquetFile(f'sim2/{tag}_steps.parquet'); j=int(g.job.iloc[0]); w=set(g.key0)
            for c in range(f.num_row_groups): d=f.read_row_group(c).to_pandas(); d=d[d.time<1e5]; k=d.event.astype('int64')*4+d.arm+j*10**8; m=k.isin(w); X.append(d[m].assign(key=k[m]))
        x=pd.concat(X); x=x[x.w>=35.1-GAP[i]].sort_values(['key','trackID','time']); x[['key','trackID','u','v','w','edep','time']].to_parquet(f'dig/steps_{a}.parquet',index=False); print(a,'to digitise',len(s),s.groupby(['src','kind']).size().to_dict(),'with steps',x.key.nunique(),'of',s.key0.nunique())
