"""livefrac.py -- DREAM live fraction from 1.05 to 74 ms, three ways, per ms and pulse class (36 sub-run selections with the full pulse list, runs 79-162; runs >= 84 quoted).
 L_match : share of STRONG emulated wall x plastic coincidences (>= 1.3 x both hardware edges) that DREAM recorded within 60 ns.  No rate, no edge, no model.
 L_model : the busy model of role trigger fed with the recorded triggers, averaged over the times of the same strong coincidences.
 L_count : recorded triggers / emulated coincidences at 1.0 x the edges (the referee's estimator, with sharp hardware edges)
 table   : cal/live_fraction.csv (rate while certified live / recorded rate).  Errors: binomial on bunch-resampled counts."""
import sys,glob,os,numpy as np,pandas as pd
sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic/trigger'); os.chdir('/media/ucla/work/ntof_pass2/holistic2/eeff')
import re,ctypes
H0='/media/ucla/work/ntof_pass2/holistic/'; TD=H0+'trigger/'
src=open(TD+'livetime.py').read(); 
import tempfile; cwd=os.getcwd(); os.makedirs('cache/c',exist_ok=True); os.chdir('cache/c')      # livetime.py writes rel.c in the current folder
from busy import times
import importlib.util
spec=importlib.util.spec_from_file_location('lt',TD+'livetime.py'); lt=importlib.util.module_from_spec(spec); spec.loader.exec_module(lt); os.chdir(cwd)
Z=pd.read_parquet(TD+'zero.parquet'); lt.Z=Z
PTb=np.array([[119.1,120.1],[142.3,141.2],[160.4,158.9],[135.4,137.9]]); WTg=np.array([[27.6,29.3,28.5,30.4],[36.8,36.7,37.3,36.9],[39.1,39.6,37.3,45.],[39.7,41.4,44.4,38.2]])
E=np.r_[1.05,1.2,1.5,np.arange(2,17,1.),18,20,22,25,28,32,40,50,74.]; n=len(E)-1; R=[]
for f in sorted(glob.glob(TD+'cand/*.parquet')):
    nm=os.path.basename(f)[:-8]; run='_'.join(nm.split('_')[:2])
    C=pd.read_parquet(f); D=pd.read_parquet(H0+f'match/slimev/{nm}_events.parquet'); B=pd.read_parquet(TD+f'pulses/{nm}.bunches.parquet'); D['zero']=0; D=lt.addzero(D,nm); D=D[D.bunch.isin(B.bunch)].sort_values(['bunch','t_pred_ns']); a=C.arm.to_numpy(); off=times(nm); g=C.g.to_numpy().astype(int); g=g-g.min()
    i1=C.dt1.between(-22,26); i2=C.dt2.between(-22,26); C['x']=np.minimum(C.w/WTg[a,g],np.maximum(np.where(i1,C.p1/PTb[a,0],0),np.where(i2,C.p2/PTb[a,1],0))); C['k']=C.bunch*1e9+C.t-off[a]
    t=np.maximum(D.t_pred_ns.to_numpy(),0); b=D.bunch.to_numpy().astype('i8'); K=b*1e9+t; F,W=lt.free(t/1e3,b,lt.nbuf(run)); cl=B.set_index('bunch').intensity_e10; fl=D.is_flash.to_numpy()==1
    for X in (1.0,1.3):
        S=C[C.x>=X].sort_values('k'); k=S.k.to_numpy(); k=k[np.r_[True,np.diff(k)>60]]; bb=(k//1e9).astype(int); tm=(k%1e9)/1e6; jj=np.clip(np.searchsorted(K,k),1,len(K)-1); hit=np.minimum(abs(K[jj]-k),abs(K[jj-1]-k))<60
        j=np.searchsorted(K,k-60)-1; ok=(j>=0)&(b[np.maximum(j,0)]==bb); live=ok&((k%1e9)/1e3>F[np.maximum(j,0)])
        q=pd.DataFrame(dict(b=bb,j=np.digitize(tm,E)-1,hit=hit,live=live)); q=q[(q.j>=0)&(q.j<n)]; g=q.groupby(['b','j']).agg(e=('hit','size'),h=('hit','sum'),m=('live','sum')).reset_index(); g['x']=X
        if X==1.0:
            r=pd.DataFrame(dict(b=b[~fl],j=np.digitize(t[~fl]/1e6,E)-1)); r=r[(r.j>=0)&(r.j<n)].groupby(['b','j']).size().rename('rec').reset_index(); g=g.merge(r,on=['b','j'],how='outer').fillna(0); g['x']=X
        g['ded']=g.b.map(cl)>=600; g['run']=int(run[4:]); g['nm']=nm; R.append(g)
R=pd.concat(R); R.to_parquet('cache/live_bunch.parquet'); T=pd.read_csv('/home/dylan/PycharmProjects/nTof_x17/rerun/ntof/pass2/r4/cal/live_fraction.csv'); mid=(E[1:]+E[:-1])/2; O=[]
nb=R[(R.run>=84)].groupby('ded').apply(lambda z:z[['nm','b']].drop_duplicates().shape[0])
for c in (False,True):
    tb=T[(T.runs=='82-162')&(T.cls==('ded' if c else 'par'))]
    for j in range(n):
        q=R[(R.run>=84)&(R.ded==c)&(R.j==j)]; s=q[q.x==1.3]; w=q[q.x==1.0]; L=s.h.sum()/s.e.sum(); M=s.m.sum()/s.e.sum()
        rng=np.random.default_rng(j); v=[]; v2=[]
        for arr,u,d,z in ((s,'h','e',v),(w,'rec','e',v2)):
            A,B_=arr[u].to_numpy(),arr[d].to_numpy()
            for _ in range(100): i=rng.integers(0,len(A),len(A)); z.append(A[i].sum()/B_[i].sum())
        k=tb[(tb.lo_ms<=mid[j])&(tb.hi_ms>mid[j])].live_fraction
        O.append(dict(cls='ded' if c else 'par',lo=E[j],hi=E[j+1],n_strong=int(s.e.sum()),L_match=L,e_match=np.std(v),L_model=M,L_count=w.rec.sum()/w.e.sum(),e_count=np.std(v2),table=k.iloc[0],rec_given_live=np.nan,emu_per_pulse_ms=w.e.sum()/nb[c]/(E[j+1]-E[j])))
O=pd.DataFrame(O); O['match/table']=O.L_match/O.table; O['e_mt']=O.e_match/O.table; O['count/table']=O.L_count/O.table; O['model/table']=O.L_model/O.table; O.to_csv('livefrac.csv',index=False); print(O.drop(columns='rec_given_live').round(3).to_string())
