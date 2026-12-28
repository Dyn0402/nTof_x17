"""mured.py <root> <stem> -- muon run -> tables: <stem>_trk.parquet (every charged track in the gaps of A and C of events with a trigger in any arm: entry u,v,w, slopes, w_lo,w_hi, ke, birth volume and place, mu flag, wall group trigger flag of the own arm),
<stem>_steps.parquet (drift steps, chambers with >= 1 track >= 20 mm).  Trigger = scint_cal.triggers, escale's edges, OR over the arms."""
import sys,numpy as np,pandas as pd,uproot; sys.path.insert(0,'/media/ucla/work/ntof_pass2/holistic2/escale'); import scint_cal as SC
inp,stem=sys.argv[1:3]; s=lambda a:np.char.rstrip(a.astype(str),'\x00'); K=['event','arm']; UH=np.array([[0,0,-1],[0,0,1],[1,0,0],[-1,0,0.]]); WH=np.array([[1,0,0],[-1,0,0],[0,0,1],[0,0,-1.]])
BR=['eventID','trackID','parentID','armID','detType','particle','u','v','w','edep','ke','time','px','py','pz','origin_vol','origin_proc','ox','oy','oz']
T=uproot.open(inp)['HitTree'].arrays(BR,library='np'); d=pd.DataFrame({k:(s(v) if v.dtype==object else v) for k,v in T.items()}).rename(columns=dict(eventID='event',armID='arm')); d['time']-=d.groupby('event').time.transform('min'); d=d[d.time<1e5]
q=d[~d.detType.isin(['DriftGas','AmpGas'])]; det=q.detType.to_numpy(); ch=np.where(det=='PlasticScint',np.clip(np.floor((q.u+250)/25),0,19),np.where(det=='BackScintL',20,np.where(det=='BackScintR',21,22))).astype(int)
a=q.assign(ch=ch).groupby(K+['ch']).edep.sum().unstack(fill_value=0.).reindex(columns=range(23),fill_value=0.)/1e6; b=a.to_numpy(); g=np.stack([b[:,1+4*i:5+4*i].sum(1) for i in range(4)],1); a=a.reset_index()[K]; seed=int(''.join(c for c in stem if c.isdigit())[-4:]); tr=np.zeros(len(a),bool)
for i in range(4):
    m=(a.arm==i).to_numpy(); tr[m]=np.asarray(SC.triggers(b[m][:,20:22],g[m],'DBAC'[i],np.random.default_rng([1227,seed,i]))[0],bool)
a['trg']=tr; ok=set(a.event[tr]); y=d[(d.detType=='DriftGas')&(d.arm>=2)&d.event.isin(ok)&~d.particle.isin(['gamma'])].sort_values(K+['trackID','time'],kind='stable'); kt=K+['trackID']; G=y.groupby(kt,sort=False)
L=y.drop_duplicates(kt).drop(columns=['edep','detType']).set_index(kt).join(G.agg(w_lo=('w','min'),w_hi=('w','max'),e=('edep','sum'),n=('edep','size'))).reset_index(); L=L[L.n>=3]; p=L[['px','py','pz']].to_numpy(); A=L.arm.to_numpy(); pw=(p*WH[A]).sum(1); pw=np.where(abs(pw)<1e-6,1e-6,pw); L['tu']=(p*UH[A]).sum(1)/pw; L['tv']=p[:,1]/pw; L['full']=(L.w_hi-L.w_lo)>=20
L=L.merge(a.rename(columns=dict(trg='own')),on=K,how='left'); L['own']=L.own.fillna(False).astype(bool); L=L[L.full|(L.e>3e3)]; f=L[L.full&(L.tu.abs()<.5)&(L.tv.abs()<.5)][K].drop_duplicates(); y=y.merge(f,on=K); L=L.merge(f,on=K)
for z in (L,y):
    for c in z.columns:
        if z[c].dtype==np.float64: z[c]=z[c].astype(np.float32)
L.to_parquet(stem+'_trk.parquet',index=False); y[K+['trackID','u','v','w','edep','time']].to_parquet(stem+'_steps.parquet',index=False); print(stem,'events',d.event.nunique(),'triggered',len(ok),'chambers with a track',len(f))
