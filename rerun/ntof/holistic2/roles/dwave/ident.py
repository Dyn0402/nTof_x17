"""ident.py -- window run (support rule on) against the full live_cm output (rule off): are the fits the same, and what does the rule change?"""
import pandas as pd,numpy as np,glob,sys
SKIP={'quality_ok'}; RANK={'rank','plausible','track_id','pair_ok','pair_score','q_uend_live'}
def cmp(new,old,times):
    n=pd.read_parquet(new); o=pd.read_parquet(old); t=pd.read_parquet(times).set_index('event_id').t_since_flash_ns/1e6; ms=t.reindex(o.event_id).to_numpy(); o=o[(ms>=18)&(ms<30)]
    K=['event_id','plane','p0','w','t0','chi2']; n=n.sort_values(K).reset_index(drop=True); o=o.sort_values(K).reset_index(drop=True); out=dict(cand_new=len(n),cand_full=len(o),events_same=set(n.event_id)==set(o.event_id))
    if len(n)!=len(o): 
        k=lambda d:set(zip(d.event_id,d.plane,d.p0.round(6),d.w.round(6))); a,b=k(n),k(o); out.update(only_new=len(a-b),only_full=len(b-a),events_differ=len({x[0] for x in a^b})); return out,n,o
    bad={}
    for c in o.columns:
        x,y=n[c],o[c]
        if x.dtype==object and len(x) and isinstance(x.dropna().iloc[0] if x.notna().any() else 0,np.ndarray): m=np.array([np.array_equal(np.asarray(i,float),np.asarray(j,float),equal_nan=True) if i is not None and j is not None else i is j for i,j in zip(x,y)])
        else: m=((x==y)|(x.isna()&y.isna())).to_numpy(bool)
        if not m.all(): bad[c]=(int((~m).sum()),n.event_id[~m].nunique(),float(np.nanmax(np.abs(x[~m].astype(float)-y[~m].astype(float)))) if x.dtype.kind=='f' else None)
    out['columns_that_differ(rows,events,max)']=bad; return out,n,o
if __name__=='__main__':
    for run,sub,tag,d in tuple(x for x in (('run_145','stat090_0000','260805_14H06_003','a'),('run_104','stat090_0003','260729_22H24_002','b')) if __import__('glob').glob(f'ident/{x[3]}/*candidates*')):
        r,n,o=cmp(f'ident/{d}/{run}_{sub}_{tag}_D.candidates.parquet',f'live/{run}/{sub}/D/{run}_{sub}_{tag}_D.candidates.parquet',f'trigger_times/times_{run}_{sub}.parquet'); print(tag); [print('  ',k,v) for k,v in r.items()]
        if 'only_new' in r: continue
        ch=set(n.event_id[(n.plausible!=o.plausible).to_numpy()]); k=~n.event_id.isin(ch).to_numpy(); a,b=n[k].reset_index(drop=True),o[k].reset_index(drop=True); bad={}
        for c in o.columns:
            x,y=a[c],b[c]
            if x.dtype.kind=='f': m=np.nanmax(np.abs(x-y)) if len(x) else 0; m=m if m>0 or (x.isna()!=y.isna()).any() else 0
            elif x.dtype==object: m=sum(not np.allclose(np.asarray(i,float),np.asarray(j,float),rtol=1e-5,atol=1e-4,equal_nan=True) for i,j in zip(x,y) if i is not None and not isinstance(i,str))
            else: m=int((x!=y).sum())
            if m: bad[c]=m
        print('   events whose plausible flags the rule changed',len(ch),'of',n.event_id.nunique(),'; in the other events the columns that differ (max):',bad)
