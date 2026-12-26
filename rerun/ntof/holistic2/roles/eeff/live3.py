"""live3.py -- are the emulated coincidences that DREAM misses while it is free accidental ones?  Strong candidates (>= 1.3 x edges); time difference plastic - wall relative to the arm's peak: core |dt| < 5 ns, tail 10-20 ns.
Recorded share while the busy model says free (>= 15 us, 70 us at the 4-per-1172 limit), and the share of the tail among all candidates, per class and slice."""
import os; exec(open('livefrac.py').read().split("E=np.r_[1.05")[0])
Q=[]
for f in sorted(glob.glob(TD+'cand/*.parquet')):
    nm=os.path.basename(f)[:-8]; run='_'.join(nm.split('_')[:2])
    if int(run[4:])<84: continue
    D=pd.read_parquet(H0+f'match/slimev/{nm}_events.parquet'); B=pd.read_parquet(TD+f'pulses/{nm}.bunches.parquet'); D['zero']=0; D=lt.addzero(D,nm); D=D[D.bunch.isin(B.bunch)].sort_values(['bunch','t_pred_ns']); C=pd.read_parquet(f); a=C.arm.to_numpy(); off=times(nm); g=C.g.to_numpy().astype(int); g=g-g.min()
    r1=np.where(C.dt1.abs()<40,C.p1/PTb[a,0],0); r2=np.where(C.dt2.abs()<40,C.p2/PTb[a,1],0); C['x']=np.minimum(C.w/WTg[a,g],np.maximum(r1,r2)); C['dt']=np.where(r1>=r2,C.dt1,C.dt2); C['k']=C.bunch*1e9+C.t-off[a]; S=C[C.x>=1.3].copy()
    for i in range(4):
        m=(S.arm==i)
        for bar in (0,1): S.loc[m,'dt']-=0
        h=S.dt[m&(S.t>1.5e7)]; S.loc[m,'dt']-=h.median()
    S=S.sort_values('k'); S['grp']=np.cumsum(np.r_[True,np.diff(S.k)>60]); S['ad']=S.dt.abs(); S=S.sort_values(['grp','ad']).drop_duplicates('grp')      # the best timed candidate of a group
    t=np.maximum(D.t_pred_ns.to_numpy(),0); b=D.bunch.to_numpy().astype('i8'); K=b*1e9+t; F,W=lt.free(t/1e3,b,lt.nbuf(run)); k=S.k.to_numpy(); jj=np.clip(np.searchsorted(K,k),1,len(K)-1); S['hit']=np.minimum(abs(K[jj]-k),abs(K[jj-1]-k))<60; j=np.maximum(np.searchsorted(K,k-60)-1,0); fr=(k%1e9)/1e3-F[j]; S['live']=(b[j]==(k//1e9))&(fr>np.where(W[j]>0,70,15)); S['ded']=S.bunch.map(B.set_index('bunch').intensity_e10)>=600; Q.append(S[['t','ded','dt','ad','hit','live','arm','x']].assign(nm=nm,inten=S.bunch.map(B.set_index('bunch').intensity_e10)))
Q=pd.concat(Q); Q['sl']=pd.cut(Q.t/1e6,[1.2,2,3,4,5,6,7,8,9,10,12,16,25,74]); Q.drop(columns='sl').to_parquet('cache/live3.parquet')
print(np.histogram(Q.dt[Q.t>1.6e7],np.arange(-40,41,4))[0]); print(np.histogram(Q.dt[Q.t.between(4e6,8e6)&Q.ded],np.arange(-40,41,4))[0])
Q['c']=np.select([Q.ad<5,Q.ad.between(10,20),Q.ad>25],['core','tail','out'],'mid')
for c in (False,True):
    q=Q[Q.ded==c]; A=q[q.live].groupby(['sl','c'],observed=True).hit.agg(['mean','size']).unstack('c'); n=q.groupby(['sl','c'],observed=True).size().unstack('c'); print('ded' if c else 'par'); o=pd.DataFrame({f'rec|free {v}':A['mean'][v] for v in ('core','mid','tail','out')}); o['n core']=A['size']['core']; o['tail/core']=n['tail']/n['core']; o['all/free']=q[q.ad<20].groupby('sl',observed=True).hit.mean(); o['core/all']=q[q.ad<5].groupby('sl',observed=True).hit.mean(); print(o.round(4).to_string())
