"""sel3.py -- events for the digitiser from the normal wrap: files with steps (b12prod k_000-k_015, b12test).  Pairs with true separation >= 24 mm: all; below: 1/3; x-ray and lone: up to NX, NL per chamber; near: from the first 14 files.  Weight wt = 1 / sampling fraction (against ALL files of the list, for counting use truth_normal.parquet).
-> dig/sel_{A,C}.parquet, dig/steps_{A,C}.parquet (same columns as holistic/digi).  Order: batch 0.. = pairs and x-rays mixed, then near and lone"""
import sys,os,numpy as np,pandas as pd,pyarrow.parquet as pq; from concurrent.futures import ProcessPoolExecutor
S='/media/ucla/work/ntof_pass2/holistic2/geant/'; O=S+'dig/'; NX,NL=1500,1000; GAP={'A':27.7,'C':29.1}; G4={'A':2,'C':3}
T=pd.read_parquet(O+'truth_normal.parquet'); has=[t for t in T.tag.unique() if os.path.exists(S+f'sim/prod/{t}_steps.parquet')]; J=T.groupby('tag').job.first(); first=[t for t in has if t[0]=='t' or t<='k_007']
def sel(a):
    t=T[(T.arm==G4[a])&T.tag.isin(has)]; r=np.random.RandomState({'A':91,'C':92}[a]); p=t[t.kind=='pair']; far=p.s>=24; q=[p[far].assign(ps=1.),p[~far].sample(frac=1/3,random_state=r).assign(ps=1/3)]
    for k,n in (('xray',NX),('lone',NL)): g=t[t.kind==k]; m=min(n,len(g)); q.append(g.sample(m,random_state=r).assign(ps=m/len(g)))
    g=t[(t.kind=='near')&t.tag.isin(first)]; q.append(g.assign(ps=len(g)/(t.kind=='near').sum())); s=pd.concat(q); s['late']=s.kind.isin(['near','lone']); s=s.sample(frac=1,random_state=r).sort_values('late',kind='stable').reset_index(drop=True); s['key']=s.job.astype('int64')*10**8+s.event.astype('int64')*4+s.arm; assert s.key.is_unique; return s
def one(a):
    tag,want=a; f=pq.ParquetFile(S+f'sim/prod/{tag}_steps.parquet'); out={c:[] for c in want}
    for i in range(f.num_row_groups):
        d=f.read_row_group(i).to_pandas(); d=d[d.time<1e5]; k=d.event.astype('int64')*4+d.arm
        for c,w in want.items(): m=k.isin(w); out[c].append(d[m].assign(key=k[m]+int(J[tag])*10**8))
    return {c:pd.concat(v) for c,v in out.items()}
if __name__=='__main__':
    Q={a:sel(a) for a in 'AC'}; [print(a,q.kind.value_counts().to_dict()) for a,q in Q.items()]
    with ProcessPoolExecutor(4) as X: R=list(X.map(one,[(t,{a:set(((q.event.astype('int64')*4+q.arm)[q.tag==t]).tolist()) for a,q in Q.items()}) for t in has]))
    for a in 'AC':
        x=pd.concat([r[a] for r in R],ignore_index=True); x=x[x.w>=35.1-GAP[a]].rename(columns=dict(track='trackID')).sort_values(['key','trackID','time']); print(a,'selected',len(Q[a]),'with steps',x.key.nunique(),'rows',len(x)); x[['key','trackID','u','v','w','edep','time']].to_parquet(O+f'steps_{a}.parquet',index=False); Q[a].to_parquet(O+f'sel_{a}.parquet',index=False)
