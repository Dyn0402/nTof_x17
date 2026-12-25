"""emu2.py -- event-by-event comparison of the emulated trigger (hard edges, |plastic - wall - 2| < 24 ns, OR over arms) with the DREAM triggers, all sample files.
missing = emulated, >= 15 us (70 us at the 4-per-1172-us limit) after DREAM became free, no DREAM trigger within 60 ns.  extra = DREAM trigger without an emulated one within 60 ns. -> emu2.csv, extra.parquet"""
import glob,os,numpy as np,pandas as pd
from busy import times,H0,PT,WT
PTb=np.array([[119.1,120.1],[142.3,141.2],[160.4,158.9],[135.4,137.9]]); WTg=np.array([[27.6,29.3,28.5,30.4],[36.8,36.7,37.3,36.9],[39.1,39.6,37.3,45.],[39.7,41.4,44.4,38.2]])
from livetime import free,nbuf,addzero
T=[(1.05,2),(2,4),(4,8),(8,12),(12,16),(16,25),(25,40),(40,74)]; R=[];X=[]
for f in sorted(glob.glob('cand/*.parquet')):
    n=os.path.basename(f)[:-8]; run='_'.join(n.split('_')[:2]); C=pd.read_parquet(f); E=pd.read_parquet(H0+f'match/slimev/{n}_events.parquet'); B=pd.read_parquet(f'pulses/{n}.bunches.parquet'); E['zero']=0; E=addzero(E,n); E=E[E.bunch.isin(B.bunch)].sort_values(['bunch','t_pred_ns']); a=C.arm.to_numpy(); off=times(n)
    g=C.g.to_numpy().astype(int); g=g-g.min(); in1=(C.p1>=PTb[a,0])&(C.dt1.between(-22,26)); in2=(C.p2>=PTb[a,1])&(C.dt2.between(-22,26)); C['x']=np.minimum(C.w/WTg[a,g],np.maximum(np.where(in1,C.p1/PTb[a,0],0),np.where(in2,C.p2/PTb[a,1],0))); C['tc']=C.t-off[a]
    S=C[C.x>=1].copy(); S['k']=S.bunch*1e9+S.tc; S=S.sort_values('k'); k=S.k.to_numpy(); g=np.cumsum(np.r_[True,np.diff(k)>60]); S['grp']=g; G=S.groupby('grp').agg(k=('k','first'),x=('x','max'),arm=('arm','first'),na=('arm','nunique')); k=G.k.to_numpy()
    t=np.maximum(E.t_pred_ns.to_numpy(),0); b=E.bunch.to_numpy().astype('i8'); D=b*1e9+t; F,W=free(t/1e3,b,nbuf(run)); j=np.searchsorted(D,k-500)-1; ok=(j>=0)&(b[j]==(k//1e9)); fr=(k%1e9)/1e3-F[j]; live=ok&(fr>np.where(W[j]>0,70,15)); jj=np.clip(np.searchsorted(D,k),1,len(D)-1); hit=np.minimum(abs(D[jj]-k),abs(D[jj-1]-k))<60
    tm=(k%1e9)/1e6; fl=E.is_flash.to_numpy()==1; q=np.clip(np.searchsorted(k,D),1,len(k)-1); near=np.minimum(abs(k[q]-D),abs(k[q-1]-D))
    # loose candidate next to an unmatched DREAM trigger
    C=C.assign(k=C.bunch*1e9+C.tc).sort_values('k'); ck=C.k.to_numpy(); cx=C.x.to_numpy(); cw=(C.w/WT[C.arm.to_numpy()]).to_numpy(); cp=(np.maximum(C.p1,C.p2)/PT[C.arm.to_numpy()]).to_numpy()
    for lo,hi in T:
        m=live&(tm>=lo)&(tm<hi); d=(~fl)&(t/1e6>=lo)&(t/1e6<hi); R.append(dict(n=n,run=int(run[4:]),lo=lo,hi=hi,nb=len(B),emu=((tm>=lo)&(tm<hi)).sum(),live=m.sum(),miss=(m&~hit).sum(),live_s=(m&(G.x.to_numpy()>1.15)).sum(),miss_s=(m&~hit&(G.x.to_numpy()>1.15)).sum(),dream=d.sum(),extra=(d&(near>60)).sum()))
    for i in np.flatnonzero((~fl)&(near>60)):
        a0,a1=np.searchsorted(ck,[D[i]-80,D[i]+80]); 
        if a1>a0: m=a0+np.argmax(np.minimum(cw[a0:a1],cp[a0:a1])); X.append((n,t[i]/1e6,cw[m],cp[m]))
        else: X.append((n,t[i]/1e6,0,0))
R=pd.DataFrame(R); R.to_csv('emu2.csv',index=False); X=pd.DataFrame(X,columns=['n','t','w','p']); X.to_parquet('extra.parquet')
for nm,z in (('79/81',R[R.run<84]),('84+',R[R.run>=84])):
    g=z.groupby(['lo','hi'])[['nb','emu','live','miss','live_s','miss_s','dream','extra']].sum(); g['miss%']=100*g.miss/g.live; g['miss strong%']=100*g.miss_s/g.live_s; g['extra%']=100*g.extra/g.dream; print(nm); print(g.round(2).to_string())
print('extra: nothing loose nearby %.2f; below-edge pair nearby %.2f'%((X.w==0).mean(),(X.w>0).mean())); print(X.assign(b=np.digitize(X.t,[2,4,8,12,25])).groupby('b').agg(n=('w','size'),none=('w',lambda s:(s==0).mean()),w=('w',lambda s:s[s>0].median()),p=('p',lambda s:s[s>0].median())).round(2).to_string())
g=R[R.lo>=25].groupby('run')[['live_s','miss_s','dream','extra']].sum(); g['m']=100*g.miss_s/g.live_s; g['x']=100*g.extra/g.dream; print(g.round(2).T.to_string())
