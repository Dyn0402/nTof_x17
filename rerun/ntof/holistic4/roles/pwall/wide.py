"""wide.py <0|1> -- like second/wall/wd.py+slim.py, but wall-plastic window +-40 ns (each end of a group within +-40 ns of plastic + 7 ns), one entry per arm for bars within 40 ns, accidentals from four shifts (+-250, +-400 ns). All pulses >= 1 ms. Also the old +-12 ns window around the median offset per run, bar and group. -> wide_<k>.parquet"""
import glob,sys,numpy as np,pandas as pd,scint_cal as SC
H='/media/ucla/work/ntof_pass2/holistic/trigger/pulses/'; fs=sorted(f for f in glob.glob(H+'run_*.parquet') if 'bunches' not in f); O=[]; SH=(0,250,-250,400,-400); k0=int(sys.argv[1]); W=40
for n,f in enumerate(fs):
    if n%2!=k0: continue
    b=pd.read_parquet(f.replace('.parquet','.bunches.parquet')); d=pd.read_parquet(f); d=d[d.bunch.isin(b.bunch)&(d.t_ns>9.5e5)]; d['k']=(d.bunch-d.bunch.min()).astype('f8')*1e8+d.t_ns; ppp=b.intensity_e10.sum()/700.
    for a in range(4):
        A='ABCD'[a]; p=d[d.det==a+4].copy(); p['E']=np.where(p.detn==1,SC.plastic_MeV(p.mV,A+'1')[0],SC.plastic_MeV(p.mV,A+'2')[0]); p=p.sort_values('k').reset_index(drop=True); ks=p.k.to_numpy()
        q=p[(p.E>=1.4)&(p.t_ns>=1.2e6)&(p.t_ns<7.95e7)]; i0=q.index.to_numpy(); eo=np.zeros(len(q)); dl=np.zeros(len(q))
        for s in(-3,-2,-1,1,2,3): j=np.clip(i0+s,0,len(p)-1); m=(np.abs(ks[j]-ks[i0])<W)&(p.detn.to_numpy()[j]!=q.detn.to_numpy()); eo=np.maximum(eo,np.where(m,p.E.to_numpy()[j],0))
        r=pd.DataFrame(dict(f=n,arm=np.int8(a),bar=q.detn,t=(q.t_ns/1e6).astype('f4'),E=q.E.astype('f4'),Eo=eo.astype('f4'))); w=d[d.det==a]; t=q.k.to_numpy()+7; ed=np.array([SC.edge(f'W{A}{g+1}') for g in range(4)]); ds=np.zeros((len(q),4,2,5),'f4'); mm=ds.copy()
        for e in range(1,9):
            u=w[w.detn==e].sort_values('k'); kk,mv=u.k.to_numpy(),u.mV.to_numpy()
            for i,sh in enumerate(SH):       # largest pulse inside the window
                lo=np.searchsorted(kk,t+sh-W); hi=np.searchsorted(kk,t+sh+W); best=np.zeros(len(t),'f4'); bt=np.full(len(t),999.,'f4')
                for z in range(4): ok=lo+z<hi; jj=np.minimum(lo+z,len(kk)-1); bb=ok&(mv[jj]>best); best[bb]=mv[jj][bb]; bt[bb]=(kk[jj]-t-sh)[bb]
                mm[:,(e-1)//2,(e-1)%2,i]=best; ds[:,(e-1)//2,(e-1)%2,i]=bt
        s=np.where((mm>0).all(2),mm.sum(2),0)/ed[None,:,None]; r['x']=s[...,0].max(1).astype('f4'); r['g']=np.where(s[...,0].max(1)>1,s[...,0].argmax(1),-1).astype('i1'); r['acc']=((s[...,1:].max(1)>1).mean(1)).astype('f4'); r['nacc']=(s[...,1:].max(1)>1).sum(1).astype('i1'); gi=s[...,0].argmax(1); r['dt']=ds[np.arange(len(q)),gi,:,0].mean(1).astype('f4')
        r['n12']=False; mt=ds[...,0].mean(2)
        for g in range(4):
            for bb in(1,2): m=(q.detn==bb).to_numpy()&(s[:,g,0]>1); late=m&(q.t_ns.to_numpy()>2e7); r.loc[m&(np.abs(mt[:,g]-np.median(mt[late,g]))<12),'n12']=True
        r['ppp']=np.float32(ppp); O.append(r)
    print(n,flush=True)
pd.concat(O).to_parquet(f'wide_{k0}.parquet',index=False)
