"""t1d.py -- P(wall) for late (45-78 ms) plastic pulses 3-9 MeV against the coincidence window: group sum of both ends (each end +-W of the plastic+7 ns), accidentals from +-300,500 ns. Edge and lower thresholds. -> t1d.csv, t1d_ev.parquet"""
import glob,numpy as np,pandas as pd,scint_cal as SC,sys
H='/media/ucla/work/ntof_pass2/holistic/trigger/pulses/'; fs=sorted(f for f in glob.glob(H+'run_*.parquet') if 'bunches' not in f); O=[]; WI=(8,12,16,20,25,30,40,60); SH=(0,300,-300,500,-500)
for n,f in enumerate(fs):
    b=pd.read_parquet(f.replace('.parquet','.bunches.parquet')); d=pd.read_parquet(f); d=d[d.bunch.isin(b.bunch)&(d.t_ns>4.4e7)]; d['k']=(d.bunch-d.bunch.min()).astype('f8')*1e8+d.t_ns
    for a in range(4):
        A='ABCD'[a]; p=d[d.det==a+4].copy(); p['E']=np.where(p.detn==1,SC.plastic_MeV(p.mV,A+'1')[0],SC.plastic_MeV(p.mV,A+'2')[0]); p=p.sort_values('k').reset_index(drop=True)
        ks=p.k.to_numpy(); q=p[(p.E>=2)&(p.E<14)&(p.t_ns>=4.5e7)&(p.t_ns<7.8e7)]; r=pd.DataFrame(dict(f=n,arm=a,bar=q.detn,t=q.t_ns/1e6,E=q.E)); eo=np.zeros(len(q)); i0=q.index.to_numpy()
        for s in(-2,-1,1,2): j=np.clip(i0+s,0,len(p)-1); m=(np.abs(ks[j]-ks[i0])<12)&(p.detn.to_numpy()[j]!=q.detn.to_numpy()); eo=np.maximum(eo,np.where(m,p.E.to_numpy()[j],0))
        r['Eo']=eo; w=d[d.det==a]; t=q.k.to_numpy()+7; ds=np.zeros((len(q),4,2,len(SH)),'f4'); mm=ds.copy()
        for e in range(1,9):
            u=w[w.detn==e].sort_values('k'); kk,mv=u.k.to_numpy(),u.mV.to_numpy()
            for i,sh in enumerate(SH):
                j=np.clip(np.searchsorted(kk,t+sh),1,len(kk)-1); j=np.where(np.abs(kk[j]-t-sh)<np.abs(kk[j-1]-t-sh),j,j-1); ds[:,(e-1)//2,(e-1)%2,i]=kk[j]-t-sh; mm[:,(e-1)//2,(e-1)%2,i]=mv[j]
        for g in range(4):
            for z in(0,1): r[f't{g}{z}']=ds[:,g,z,0]; r[f'm{g}{z}']=mm[:,g,z,0]
        ed=np.array([SC.edge(f'W{A}{g+1}') for g in range(4)])
        for i in range(len(SH)):
            for W in WI: s=(mm[...,i]*(np.abs(ds[...,i])<W)); r[f'x{W}_{i}']=(s.sum(2)/ed*(s>0).all(2)).max(1).astype('f4')
        O.append(r)
d=pd.concat(O); d.to_parquet('t1d_ev.parquet',index=False); d=d[(d.E>=3)&(d.E<9)&(d.E>=d.Eo)]; R=[]
for arm in(-1,0,1,2,3):
    q=d if arm<0 else d[d.arm==arm]
    for W in WI:
        o=dict(arm='all' if arm<0 else 'ABCD'[arm],W=W,n=len(q))
        for nm,c in(('edge',1.),('half',.5),('any',1e-6)): h=(q[f'x{W}_0']>c).mean(); ac=np.mean([(q[f'x{W}_{i}']>c).mean() for i in range(1,5)]); o[nm]=(h-ac)/(1-ac); o['acc_'+nm]=ac
        R.append(o)
R=pd.DataFrame(R); R.to_csv('t1d.csv',index=False); print(R.round(4).to_string())
