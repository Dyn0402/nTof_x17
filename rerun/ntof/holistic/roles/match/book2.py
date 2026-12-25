"""book2.py -- every recorded DREAM trigger (alltrig, from decoded_root) gets one terminal reason; burst structure and flash check from the raw time stamps.
-> book2.csv (per sub-run), bursts.parquet (per burst), zero_t.npz (time histograms, 0.25 ms bins: all recorded, zero-hit; per run)"""
from common import *; import pandas as pd,numpy as np
S1='/media/ucla/work/ntof_pass1/context_r2/stage1'; bt=pd.read_parquet('bunch_all.parquet'); rows=[];BU=[]; H={}
E=np.arange(0,80.01,.25)
for run,sub in subruns():
    f=f'alltrig/{run}_{sub}.parquet'
    if not os.path.exists(f): continue
    d=pd.read_parquet(f); n0=len(d); d=d.sort_values(['ts','eventId']); dup=int(d.eventId.duplicated().sum()); d=d.drop_duplicates('eventId')
    t=d.ts.values*10; br=np.cumsum(np.r_[0,np.diff(t)>5e8]); d['br']=br; t0=pd.Series(t).groupby(br).transform('first').values; d['ms']=(t-t0)/1e6
    s=pd.read_parquet(f'{S1}/candidates_{run}_{sub}.parquet',columns=['eventId','cls','n_hits']).drop_duplicates('eventId')
    e=pd.concat([pd.read_parquet(x,columns=['eventId','bunch','is_flash','matched','t_dream_ns']).assign(nt=int(x.split('_')[-2])) for x in glob.glob(f'slimev/{run}_{sub}_2*_events.parquet')])
    d=d.merge(s[['eventId','n_hits']],on='eventId',how='left').merge(e,on='eventId',how='left'); d['inS1']=d.n_hits.notna(); d['inSl']=d.bunch.notna()
    g=d.groupby('br'); B=g.agg(n=('ms','size'),bunch=('bunch','median'),nt=('nt','first'),t1=('ms',lambda x:x.values[1] if len(x)>1 else np.nan),tmax=('ms','max'),nz=('inS1',lambda x:(~x).sum()),nsl=('inSl','sum'),nh=('n_hits','first'),ts=('ts','first'),fl_ok=('is_flash','first'))
    B['run']=run;B['subrun']=sub; BU.append(B.reset_index())
    d['bb']=B.bunch.reindex(d.br).notna().values; d['big']=(B.n>=20).reindex(d.br).values
    fl=d.ms.values==0
    z=(~d.inS1)
    why=np.select([d.inSl&(d.is_flash==1),d.inSl&(d.matched==1),d.inSl,z&d.bb,d.bb,~d.bb&d.big&z,~d.bb&d.big],['flash','matched','unmatched','zero_hit','other_in_bunch','burst_no_ntof_zero','burst_no_ntof'],'small_burst')
    r=dict(run=run,subrun=sub,n_rec=n0,dup=dup,n_burst=len(B),n_burst_big=int((B.n>=20).sum()),n_burst_noNT=int(((B.n>=20)&B.bunch.isna()).sum()),stage1_not_rec=int((~s.eventId.isin(d.eventId)).sum()),tdiff=float(np.nanmax(np.abs(d.t_dream_ns/1e6-d.ms))) )
    r.update({k:int(v) for k,v in pd.Series(why).value_counts().items()}); 
    # n_TOF bunches with beam inside the joined range but without a DREAM burst
    miss=0
    for nt,q in B[B.bunch.notna()].groupby('nt'): u=np.unique(q.bunch.astype(int)); miss+=int(u[-1]-u[0]+1-len(u))
    r['bunch_gaps']=miss; rows.append(r)
    k=d.bb&d.big&(d.ms>0); H[run]=H.get(run,0)+np.array([np.histogram(d.ms[k],E)[0],np.histogram(d.ms[k&z],E)[0]])
R=pd.DataFrame(rows).fillna(0); R.to_csv('book2.csv',index=False); pd.concat(BU).to_parquet('bursts.parquet'); np.savez('zero_t.npz',**H)
n=R.select_dtypes('number'); print(n.sum().to_string()); print('max tdiff',R.tdiff.max())
A=sum(H.values()); b=np.add.reduceat(A,np.arange(0,320,20),axis=1); print('5 ms bins all',b[0]);print('zero',b[1]);print('frac',np.round(b[1]/b[0],4))
B=pd.concat(BU); q=B[(B.n>=20)]; print('bursts>=20',len(q),'t1<0.9ms',(q.t1<.9).sum(),'t1 0.9-.99',((q.t1<.99)&(q.t1>=.9)).sum(),'t1>1.5',(q.t1>1.5).sum()); print(q[(q.t1<.98)|(q.t1>2)][['run','subrun','br','n','bunch','t1','nh']].to_string()); print('tmax>76',(q.tmax>76).sum(),q.tmax.max())
