"""Trigger candidates of the pulled pulse trees, with the DREAM trigger that followed. -> cand/<run>_<sub>.parquet
Wall group sum: the two ends within 50 ns (30 ns loses 6-10 % of group D3) (an unpaired end counts alone). Plastic: the largest pulse of each bar within +-40 ns of the usual wall-plastic delay of the arm.
One row per (wall-active cluster per arm, 100 ns): s0-s3 (mV), p1 p2 (mV), t, T_dream - t (nearest trigger), time since the previous DREAM trigger."""
import sys,os,glob,numpy as np,pandas as pd
def cands(P,delay=None,wmin=8.):
    out=[]
    for a in range(4):
        W=P[(P.fam==0)&(P.arm==a)]; S=P[(P.fam==1)&(P.arm==a)]
        key=lambda d:d.bunch.to_numpy('f8')*1e9+d.tof.to_numpy()
        R=[]
        for g in range(4):
            e1,e2=W[W.ch==2*g+1],W[W.ch==2*g+2]; k1,k2=key(e1),key(e2); o=np.argsort(k1);k1=k1[o];a1=e1.amp.to_numpy()[o]; o=np.argsort(k2);k2=k2[o];a2=e2.amp.to_numpy()[o]
            j=np.clip(np.searchsorted(k2,k1),1,len(k2)-1); j=np.where(np.abs(k2[j]-k1)<np.abs(k2[j-1]-k1),j,j-1); ok=np.abs(k2[j]-k1)<=50
            used=np.zeros(len(k2),bool); used[j[ok]]=True
            R+= [pd.DataFrame(dict(k=k1[ok],g=g,s=a1[ok]+a2[j[ok]],d=k2[j[ok]]-k1[ok],r=a1[ok]/(a1[ok]+a2[j[ok]]))),pd.DataFrame(dict(k=k1[~ok],g=g,s=a1[~ok],d=np.nan,r=1.)),pd.DataFrame(dict(k=k2[~used],g=g,s=a2[~used],d=np.nan,r=0.))]
        R=pd.concat(R); R=R[R.s>=wmin].sort_values('k').reset_index(drop=True)
        sk=[];sa=[]
        for b in (1,2):
            q=S[S.ch==b]; k=key(q); o=np.argsort(k); sk.append(k[o]); sa.append(q.amp.to_numpy()[o])
        # delay plastic - wall, from large pulses
        big=R[R.s>40].k.to_numpy(); kk=np.sort(np.concatenate([sk[b][sa[b]>100] for b in (0,1)])); j=np.clip(np.searchsorted(kk,big),1,len(kk)-1); d=np.where(np.abs(kk[j]-big)<np.abs(kk[j-1]-big),kk[j]-big,kk[j-1]-big); d=d[np.abs(d)<100]; h=np.histogram(d,np.arange(-100,101,5)); c=h[1][h[0].argmax()]+2.5; dl=np.median(d[np.abs(d-c)<20])
        # cluster wall signals in 40 ns
        cl=np.r_[0,np.cumsum(np.diff(R.k)>40)]; R['cl']=cl
        G=R.pivot_table(index='cl',columns='g',values='s',aggfunc='max').reindex(columns=range(4)).fillna(0); G.columns=[f's{i}' for i in range(4)]
        G['k']=R.sort_values('s').groupby('cl').k.last(); G['dend']=R.sort_values('s').groupby('cl').d.last()
        for b in (0,1):
            lo,hi=np.searchsorted(sk[b],G.k+dl-40),np.searchsorted(sk[b],G.k+dl+40); v=np.zeros(len(G)); tm=np.full(len(G),np.nan); n=hi-lo
            for i in range(int(n.max()) if len(n) else 0):
                m=n>i; c=sa[b][np.minimum(lo+i,len(sa[b])-1)]; m&=c>v; v[m]=c[m]; tm[m]=sk[b][np.minimum(lo+i,len(sa[b])-1)][m]
            G[f'p{b+1}']=v; G[f'dp{b+1}']=tm-G.k-dl
        G['arm']=a; G['delay']=dl; out.append(G[(G.p1>0)|(G.p2>0)|(G[[f's{i}' for i in range(4)]].max(axis=1)>20)])
    C=pd.concat(out,ignore_index=True); C['bunch']=(C.k//1e9).astype(int); C['tof']=C.k%1e9; return C.drop(columns='k')
def dream(run,sub,bs):
    """DREAM trigger times in each arm's tof frame, from the slim hits (tof - dt)."""
    T=pd.read_parquet(f'/media/ucla/work/ntof_pass2/ana/trigtime/trigtime_{run}_{sub}.parquet'); T=T[(T.is_flash==0)&(T.matched==1)&T.bunch.isin(bs)]
    h=pd.read_parquet(f'/media/dylan/data/x17/sept26_prelim/slim/ntof_hits_{run}_{sub}.parquet',columns=['eventId','det','tof','dt_ns']); h=h[h.det<4]; h['o']=h.tof.astype('f8')-h.dt_ns
    h=h.merge(T[['eventId','bunch','t_pred_ns']],on='eventId'); off=(h.o-h.t_pred_ns).groupby([h.det,h.bunch]).median()
    return T,off
def match(C,T,off):
    r=[]
    for (b,a),c in C.groupby(['bunch','arm']):
        q=np.sort(T.t_pred_ns[T.bunch==b].to_numpy('f8'))
        if len(q)<2 or (a,b) not in off.index: continue
        t=c.tof.to_numpy()-off[(a,b)]; i=np.clip(np.searchsorted(q,t),1,len(q)-1); i=np.where(np.abs(q[i]-t)<np.abs(q[i-1]-t),i,i-1)
        i2=np.searchsorted(q,t-300)-1   # last trigger clearly before this candidate
        r.append(c.assign(t=t/1e6,dt=q[i]-t,since=np.where(i2>=0,t-q[np.maximum(i2,0)],np.nan)/1e3,tfirst=q[0]/1e6,tlast=q[-1]/1e6))
    return pd.concat(r,ignore_index=True)
if __name__=='__main__':
    os.makedirs('cand',exist_ok=True)
    for f in sorted(glob.glob('pulses/run*_[0-9]*.parquet')):
        n=os.path.basename(f)[:-8]; o=f'cand/{n}.parquet'
        if n.endswith('_bunch') or os.path.exists(o): continue
        run,sub='_'.join(n.split('_')[:2]),'_'.join(n.split('_')[2:]); P=pd.read_parquet(f); B=pd.read_parquet(f[:-8]+'_bunch.parquet'); C=cands(P); T,off=dream(run,sub,B.bunch); C=match(C,T,off).merge(B,on='bunch'); C['run']=int(run[4:]); C.to_parquet(o,index=False)
        print(n,len(P),len(C),C.groupby('arm').delay.first().round(1).to_dict(),'DREAM trig',len(T),'near cand',(C.dt.abs()<150).sum(),flush=True)
