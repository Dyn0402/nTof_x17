"""Liquids: prompt coincidence with a wall x plastic trigger of the same arm vs plastic mV; pulse-shape (afast/area) for coincident and free pulses, early and late."""
import warnings; warnings.filterwarnings('ignore')
import pandas as pd,numpy as np,glob,os
WT=np.array([26,35,38,37.]);PT=np.array([118,140,157,135.]); R=[];S=[]
for f in sorted(glob.glob('cand/*.parquet')):
    n=os.path.basename(f)[:-8]; C=pd.read_parquet(f); C=C[C.t>5]; P=pd.read_parquet(f'pulses/{n}.parquet',columns=['fam','arm','bunch','tof','t','amp','area','afast','fwhm','pu'],filters=[('fam','==',2)]); P=P[P.t>5]
    for a in range(4):
        c=C[(C.arm==a)&(C[[f's{i}' for i in range(4)]].max(axis=1)>=WT[a])]; c=c[c[['p1','p2']].max(axis=1)>=PT[a]]; L=P[P.arm==a]
        kl=L.bunch.to_numpy('f8')*1e9+L.tof.to_numpy(); o=np.argsort(kl); kl=kl[o]; L=L.iloc[o]; kc=c.bunch.to_numpy('f8')*1e9+c.tof.to_numpy()
        for lab,sh in(('on',0),('off',-600)):
            lo,hi=np.searchsorted(kl,kc+sh-80),np.searchsorted(kl,kc+sh+120); i=np.minimum(lo,len(kl)-1); hit=hi>lo; am=np.where(hit,L.amp.to_numpy()[i],0); d=np.where(hit,kl[i]-kc-sh,np.nan)
            R.append(pd.DataFrame(dict(run=n,arm=a,lab=lab,t=c.t.to_numpy(),p=c[['p1','p2']].max(axis=1).to_numpy(),hit=hit,am=am,d=d,ar=np.where(hit,L.area.to_numpy()[i],0),af=np.where(hit,L.afast.to_numpy()[i],0))))
        S.append(L.assign(run=n)[['run','arm','t','amp','area','afast','fwhm','pu']].iloc[::5])
R=pd.concat(R);S=pd.concat(S); R.to_parquet('liq_coinc.parquet'); S.to_parquet('liq_free.parquet')
on=R[R.lab=='on'];off=R[R.lab=='off']
for a in range(4):
    x=on[(on.arm==a)];y=off[off.arm==a]; h=x[x.hit&(x.t>20)]; print('ABCD'[a],'delay med',round(h.d.median(),1),'iqr',np.round(h.d.quantile([.25,.75]).tolist(),1))
    for lo,hi in((5,12),(12,25),(25,79)):
        q=x[(x.t>lo)&(x.t<hi)];z=y[(y.t>lo)&(y.t<hi)]; b=pd.cut(q.p/PT[a],[1,1.3,1.7,2.2,3,20]);bz=pd.cut(z.p/PT[a],[1,1.3,1.7,2.2,3,20]); print('  t',lo,hi,'P(liq) on',q.groupby(b).hit.mean().round(4).tolist(),'off',round(z.hit.mean(),4),'n',len(q),'q50 amp',round(q[q.hit].am.median(),1))
    s=S[(S.arm==a)&(S.amp>30)]; s=s.assign(r=s.afast/s.area,sh=s.area/s.amp); print('  free afast/area q',s.groupby(pd.cut(s.t,[5,12,25,79])).r.quantile([.05,.5,.95]).unstack().round(3).values.tolist(),'area/amp',s.groupby(pd.cut(s.t,[5,12,25,79])).sh.quantile([.05,.5,.95]).unstack().round(1).values.tolist()); q=h[h.am>30]; print('  coinc area/amp',(q.ar/q.am).quantile([.05,.5,.95]).round(1).tolist(),'afast/area',(q.af/q.ar).quantile([.05,.5,.95]).round(3).tolist(), 'rate free late /ms/bunch')
