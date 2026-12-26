"""rawtof.py -- beam-off test of the arm-to-arm zero.  Raw n_TOF clock (tof, no stored flash time), mean of both ends of the wall group.
on : late two-wall events of ~24 production sub-runs -> cache/raw_on_{AC,BD}.parquet    off: wall pairs within 25 ns + plastics in the beam-off trees 224678-687 -> cache/raw_off_{AC,BD}.parquet"""
import sys,glob,os,numpy as np,pandas as pd,pyarrow.parquet as pq,uproot
sys.path.insert(0,'/home/dylan/PycharmProjects/nTof_x17')
def grp(d,k):  # d: detn,tof,amp + key cols k -> best group with both ends within 15 ns
    d=d.sort_values('amp',ascending=False).drop_duplicates(k+['detn']); d=d.assign(g=(d.detn-1)//2); q=d[d.detn%2==1].merge(d[d.detn%2==0],on=k+['g'],suffixes=('1','2')); q['dd']=q.tof1-q.tof2; q=q[q.dd.abs()<15]; q['aa']=(q.amp1*q.amp2)**.5; q['t']=(q.tof1+q.tof2)/2; return q.sort_values('aa',ascending=False).drop_duplicates(k)[k+['g','t','aa','dd']]
if sys.argv[1]=='on':
    for p in ('AC','BD'):
        F=pd.read_parquet(f'cache/fl_{p}.parquet'); F=F[F.t_ns>20e6]; S=F.groupby(['run','sub']).size().sort_values(ascending=False).index[::12] ; O=[]
        for r,s in S:
            f=F[(F.run==r)&(F['sub']==s)]; h=pq.read_table(f'/media/ucla/work/ntof_pass1/context_r2/slim/ntof_hits_run_{r}_{s}.parquet',columns=['eventId','det','detn','tof','amp','dt_ns'],filters=[('is_control','==',0),('det','in',['ABCD'.index(p[0]),'ABCD'.index(p[1])]),('dt_ns','>',-120.),('dt_ns','<',120.)]).to_pandas(); h=h[h.eventId.isin(f.eventId)]; h['tof']=h.tof.astype(float)
            a,b=[grp(h[h.det=='ABCD'.index(x)],['eventId']) for x in p]; O.append(a.merge(b,on='eventId',suffixes=('0','1')).merge(f[['eventId','ntof_run','dw','t_ns','pmv0','pmv1','wg0','wg1']],on='eventId').assign(run=r,sub=s))
        O=pd.concat(O); O.to_parquet(f'cache/raw_on_{p}.parquet'); print(p,len(S),len(O))
else:
    from ntof_cosmics.ac_tof_beamoff import bars
    R={'AC':[],'BD':[]}
    for f in sorted(glob.glob('/media/dylan/data/x17/beam_july/ntof_data/run*.parts/*.root')):
        u=uproot.open(f); W={};P={}
        for a in 'ABCD':
            x=u['WAL'+a].arrays(['BunchNumber','detn','tof','amp','satuflag'],library='np'); m=(x['tof']>5e4)&(x['satuflag']==0); w=bars({k:v[m] for k,v in x.items()}); w=w[np.argsort(w[:,0]*1e9+w[:,1])]; W[a]=w
            x=u['PSS'+a].arrays(['BunchNumber','detn','tof','amp'],library='np'); k=x['BunchNumber'].astype(float)*1e9+x['tof']; o=np.argsort(k); P[a]=(k[o],x['amp'][o],x['detn'][o])
        for p in R:
            A,C=W[p[0]],W[p[1]]; kA,kC=A[:,0]*1e9+A[:,1],C[:,0]*1e9+C[:,1]; lo,hi=np.searchsorted(kC,kA-30),np.searchsorted(kC,kA+30); i=np.flatnonzero(hi-lo==1); c=C[lo[i]]; q=pd.DataFrame(dict(run=int(f.split('run')[-1][:6]),t0=A[i,1],t1=c[:,1],aa0=A[i,2],aa1=c[:,2],dd0=A[i,3],dd1=c[:,3],g0=A[i,4].astype(int),g1=c[:,4].astype(int)))
            for j,(a,kk) in enumerate(((p[0],kA[i]),(p[1],kC[lo[i]]))):
                k,am,dn=P[a]; l,h=np.searchsorted(k,kk-100),np.searchsorted(k,kk+100); q[f'pa{j}']=[am[x:y].max() if y>x else 0. for x,y in zip(l,h)]
            R[p].append(q)
    for p in R: d=pd.concat(R[p]); d.to_parquet(f'cache/raw_off_{p}.parquet'); print(p,len(d))
