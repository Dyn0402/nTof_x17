"""steps.py -- select the events to digitise (all pair, near, lone_r; NP lone_p, A and C drawn with different seeds) and collect their drift-gas steps -> sel_{A,C}.parquet, steps_{A,C}.parquet"""
from dgc import *; import pyarrow.parquet as pq,glob; from concurrent.futures import ProcessPoolExecutor
NP=20000
def sel(ch):
    t=pd.read_parquet(O+f'truth_{ch}.parquet'); s=pd.concat([t[t.kind!='lone_p'],t[t.kind=='lone_p'].sample(NP,random_state={'A':251,'C':252}[ch])]).sample(frac=1,random_state=5).reset_index(drop=True); s['job']=s.file.str.extract(r'(b12_job\d+|p\d+)')[0]; return s
def one(a):
    fp,want=a; f=pq.ParquetFile(fp); out={c:[] for c in want}
    for i in range(f.num_row_groups):
        d=f.read_row_group(i).to_pandas(); d=d[d.time<1e8]; k=d.eventID.astype('int64')*4+d.armID
        for c,w in want.items(): m=k.isin(w); out[c].append(d[m].assign(k=k[m]))
    return {c:pd.concat(v) for c,v in out.items()}
if __name__=='__main__':
    S={c:sel(c) for c in 'AC'}; print(S['A'].file.unique()[:3],{c:S[c].kind.value_counts().to_dict() for c in 'AC'})
    J=[]
    for fp in sorted(glob.glob(P+'/g4lib2/steps_b12/*.parquet')):
        n=int(fp[-11:-8]); J.append((fp,{c:set((q.event.astype('int64')*4+q.arm)) for c in 'AC' for q in [S[c][S[c].file.str.contains(rf'job{n:03d}|p{n:03d}_')]]}))
    with ProcessPoolExecutor(2) as p: X=list(p.map(one,J))
    for c in 'AC':
        x=pd.concat([v[c] for v in X],ignore_index=True); x['key']=x.file.astype(str).str[-3:].astype('int64')*10**8+x.k; s=S[c]; n=s.file.str.extract(r'(?:job|p)(\d{3})')[0].astype('int64'); s['key']=n*10**8+s.event.astype('int64')*4+s.arm; assert s.key.is_unique
        x=x[x.w>=35.1-GAP[c]].sort_values(['key','trackID','time']); print(c,'events',len(s),'with steps',x.key.nunique(),'rows',len(x)); x[['key','trackID','u','v','w','edep','ke','time']].to_parquet(O+f'steps_{c}.parquet',index=False); s.to_parquet(O+f'sel_{c}.parquet',index=False)
